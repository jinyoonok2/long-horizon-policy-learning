"""Skills of the baseline system (PROJECT_PLAN, Planned system; decision 9).

Course runtime contract (`long_horizon.core`): a skill supplies actions only and never ends the task; the
supervisor switches skills. Each skill also reports its own estimates in `status()` (class D: the robot's own
judgement from its sensors). The rule supervisor reads them; a learned supervisor sees only its packet.

Inputs are `onboard.sensors.Observation` only. Base actions are planar moves in the map frame
(`{"base": [dx, dy, dyaw]}`); the rollout turns them into body motion (`Sensors.base_command`). Arm actions are
joint deltas and grippers absolute, as MolmoBot's command modes.

- Navigate: arms home, A* on the setup map from the pose estimate, sub-goal follower that stops for obstacles in
  head depth and checks doorways with a leaf before driving through (door state is unknown in the map).
  NavDP replaces the follower once trained.
- Approach: find the target with a pointer, place it in 3D with head depth, drive to the standing pose of
  MolmoBot's data (StandRule), re-measuring while the target is in view.
- MolmoBotSkill: pretrained MolmoBot (door+open with our handle point projected into the head camera, or pick
  without points), sharing one loaded model.
- Recover: open grippers, back off, arms home.
"""
import copy
import math

import numpy as np

from onboard import perception as pc
from onboard.planner import subgoals

GRIPPER_OPEN = -100.0
MAX_STEP_M, MAX_TURN_RAD, ARM_STEP_RAD = 0.05, 0.1, 0.05
ARMS = ("left_arm", "right_arm")
GRIPPERS = ("left_gripper", "right_gripper")


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def planar_step(pose, target_xy, target_yaw=None, *, face_motion=True, speed=MAX_STEP_M):
    """Map-frame base delta toward a target. Far away, the robot first turns to face where it drives (the head
    camera sees only ahead); near the target it moves holonomically and turns to `target_yaw`."""
    pose = np.asarray(pose, dtype=float)
    d = np.asarray(target_xy, dtype=float)[:2] - pose[:2]
    dist = float(np.hypot(*d))
    if face_motion and dist > 0.3:
        heading_error = wrap(math.atan2(d[1], d[0]) - pose[2])
        if abs(heading_error) > 0.35:
            return np.array([0.0, 0.0, float(np.clip(heading_error, -MAX_TURN_RAD, MAX_TURN_RAD))])
        move = d / dist * min(speed, dist)
        return np.array([move[0], move[1], float(np.clip(heading_error, -MAX_TURN_RAD, MAX_TURN_RAD))])
    move = d if dist <= speed else d / dist * speed
    turn = 0.0 if target_yaw is None else float(np.clip(wrap(target_yaw - pose[2]), -MAX_TURN_RAD, MAX_TURN_RAD))
    return np.array([move[0], move[1], turn])


class Body:
    """What the robot knows about itself: the arm configuration at episode start is 'home' (arms tucked, as in
    every chain start)."""

    def __init__(self, first_obs):
        self.home = {g: np.asarray(first_obs["qpos"][g], dtype=float).copy() for g in ARMS}

    def toward_home(self, obs, tolerance: float = 0.03):
        action, done = {}, True
        for g in ARMS:
            error = self.home[g] - np.asarray(obs["qpos"][g], dtype=float)
            if np.abs(error).max() > tolerance:
                done = False
            action[g] = np.clip(error, -ARM_STEP_RAD, ARM_STEP_RAD)
        for g in GRIPPERS:
            action[g] = np.array([GRIPPER_OPEN])
        return action, done


def hold():
    return {"base": np.zeros(3)}


class Navigate:
    """Drive to the current goal (a map point from the runtime's memory) along A* sub-goals.

    status: arrived, door_closed (index of the doorway found closed, else None), blocked_steps, no_path."""

    DOORWAY_NEAR_M, CHECK_BEFORE_M, ARRIVE_M = 0.4, 1.0, 0.25

    def __init__(self, planner, body, goal_fn, *, obstacle_m: float = 0.45, spacing_m: float = 0.75):
        self.planner, self.body, self.goal_fn = planner, body, goal_fn
        self.obstacle_m, self.spacing_m = obstacle_m, spacing_m
        self.doorways = [d for d in planner.setup.get("doorways", []) if d.get("has_leaf")]

    def activate(self, obs):
        self.homing, self.points, self.index = True, None, 0
        self.checks, self.passed = {}, set()
        self.state = dict(arrived=False, door_closed=None, blocked_steps=0, no_path=False, replans=0)

    def status(self):
        return dict(self.state)

    def _plan(self, obs):
        goal = self.goal_fn(obs)
        pose = obs["pose_estimate"]
        path = None if goal is None else self.planner.plan(pose[:2], goal[:2])
        if path is None:
            self.state["no_path"] = True
            self.points = None
            return
        self.state["no_path"] = False
        self.goal = np.asarray(goal, dtype=float)
        self.points = subgoals(path, self.spacing_m)
        self.index = 0
        # A doorway with a leaf on the path: stop before it and look whether it is passable.
        self.checks = {}
        dense = np.concatenate([np.linspace(a, b, 20) for a, b in zip(path[:-1], path[1:])])
        for i, door in enumerate(self.doorways):
            if i in self.passed:
                continue
            gaps = np.linalg.norm(dense - np.asarray(door["xy"]), axis=1)
            if gaps.min() < self.DOORWAY_NEAR_M:
                k = int(np.argmin(gaps))
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense[:k + 1], axis=0), axis=1))]
                before = int(np.searchsorted(s, max(0.0, s[-1] - self.CHECK_BEFORE_M)))
                self.checks[i] = dense[min(before, k)]

    def action(self, obs):
        if self.homing:
            action, done = self.body.toward_home(obs)
            if not done:
                return dict(action, base=np.zeros(3))
            self.homing = False
        if self.points is None:
            self._plan(obs)
            if self.points is None:
                return hold()
        pose = obs["pose_estimate"]
        # Doorway checks come first along the path.
        for i, point in sorted(self.checks.items(), key=lambda kv: np.linalg.norm(kv[1] - pose[:2])):
            if np.linalg.norm(point - pose[:2]) < 0.15:
                door = np.asarray(self.doorways[i]["xy"], dtype=float)
                facing = wrap(math.atan2(door[1] - pose[1], door[0] - pose[0]) - pose[2])
                if abs(facing) > 0.1:
                    return {"base": np.array([0.0, 0.0, float(np.clip(facing, -MAX_TURN_RAD, MAX_TURN_RAD))])}
                free = pc.passage_free(obs, door, pose)
                if free:
                    self.passed.add(i)
                    del self.checks[i]
                    self.state["door_closed"] = None
                    break
                self.state["door_closed"] = i
                return hold()
            break
        if self.index >= len(self.points):
            self.state["arrived"] = bool(np.linalg.norm(self.goal[:2] - pose[:2]) < self.ARRIVE_M)
            return hold()
        target = self.points[self.index]
        pending = [p for p in self.checks.values()]
        if pending:
            nearest = min(pending, key=lambda p: np.linalg.norm(p - pose[:2]))
            if np.linalg.norm(nearest - pose[:2]) < np.linalg.norm(target - pose[:2]):
                target = nearest
        if np.linalg.norm(target - pose[:2]) < 0.1 and not any(np.allclose(target, p) for p in pending):
            self.index += 1
            return self.action(obs)
        step = planar_step(pose, target)
        if np.hypot(*step[:2]) > 0 and pc.obstacle_ahead(obs, self.obstacle_m, direction=pc.to_base(
                np.asarray([pose[:2] + step[:2]]), pose)[0]):
            self.state["blocked_steps"] += 1
            if self.state["blocked_steps"] % 50 == 0:  # replan now and then; the map may be wrong
                self.state["replans"] += 1
                self.points = None
            return {"base": np.array([0.0, 0.0, step[2]])}
        self.state["blocked_steps"] = 0
        return {"base": step}

    def cancel(self):
        self.points = None


class StandRule:
    """Where MolmoBot's data places the robot relative to the target: `distance_m` from the target (horizontal,
    base centre to target), facing it. Values come from measured chain hand-overs
    (`prepared/approach/geometry.json`), not chosen here."""

    def __init__(self, distance_m: float, tolerance_m: float, yaw_tolerance_rad: float):
        self.distance_m, self.tolerance_m, self.yaw_tolerance_rad = distance_m, tolerance_m, yaw_tolerance_rad

    def pose(self, target_xy, robot_pose):
        d = np.asarray(target_xy, dtype=float)[:2] - np.asarray(robot_pose, dtype=float)[:2]
        yaw = math.atan2(d[1], d[0])
        stand = np.asarray(target_xy, dtype=float)[:2] - self.distance_m * np.array([math.cos(yaw), math.sin(yaw)])
        return np.array([stand[0], stand[1], yaw])

    def reached(self, target_xy, robot_pose) -> bool:
        d = np.asarray(target_xy, dtype=float)[:2] - np.asarray(robot_pose, dtype=float)[:2]
        yaw_error = wrap(math.atan2(d[1], d[0]) - robot_pose[2])
        return abs(np.hypot(*d) - self.distance_m) < self.tolerance_m and abs(yaw_error) < self.yaw_tolerance_rad


class Approach:
    """status: found, target_map (x y z), at_pose, scanned_rad."""

    def __init__(self, pointer, query: str, stand: StandRule, body, *, remeasure: int = 10):
        self.pointer, self.query, self.stand, self.body, self.remeasure = pointer, query, stand, body, remeasure

    def activate(self, obs):
        self.target, self.steps, self.scanned, self.homing = None, 0, 0.0, True
        self.state = dict(found=False, target_map=None, at_pose=False, scanned_rad=0.0)

    def status(self):
        return dict(self.state)

    def _measure(self, obs):
        pixels = self.pointer(obs, self.query)
        if pixels is None or len(pixels) == 0:
            return None
        points = pc.unproject(obs, pixels)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return None
        return pc.to_map(np.median(points, axis=0)[None], obs["pose_estimate"])[0]

    def action(self, obs):
        if self.homing:
            action, done = self.body.toward_home(obs)
            if not done:
                return dict(action, base=np.zeros(3))
            self.homing = False
        pose = obs["pose_estimate"]
        if self.target is None or self.steps % self.remeasure == 0:
            measured = self._measure(obs)
            if measured is not None:
                self.target = measured
        self.steps += 1
        if self.target is None:  # look around in place
            self.scanned += MAX_TURN_RAD
            self.state["scanned_rad"] = self.scanned
            return {"base": np.array([0.0, 0.0, MAX_TURN_RAD])}
        self.state.update(found=True, target_map=self.target.tolist())
        if self.stand.reached(self.target, pose):
            self.state["at_pose"] = True
            return hold()
        self.state["at_pose"] = False
        goal = self.stand.pose(self.target, pose)
        step = planar_step(pose, goal[:2], goal[2], face_motion=False, speed=0.03)
        toward = pc.to_base(np.asarray([pose[:2] + step[:2]]), pose)[0]
        if np.hypot(*step[:2]) > 1e-3 and toward[0] > 0 and pc.obstacle_ahead(
                obs, 0.2, half_width_m=0.3, direction=toward):
            return {"base": np.array([0.0, 0.0, step[2]])}
        return {"base": step}

    def cancel(self):
        pass


class MolmoBotSkill:
    """Pretrained MolmoBot. mode "door": point prompt + conditioning image (its door+open configuration), with
    the handle point from our pointer, located in 3D with head depth and projected into the head camera.
    mode "pick": no point, no conditioning image, unclamped gripper (its pick configuration)."""

    def __init__(self, shared: dict, mode: str, instruction: str, *, pointer=None, query=None, seed: int = 0):
        if mode not in ("door", "pick"):
            raise ValueError(mode)
        self.shared, self.mode, self.instruction = shared, mode, instruction
        self.pointer, self.query, self.seed = pointer, query, seed
        self.policy = None

    def activate(self, obs):
        base = self.shared["molmobot"]
        attempts = self.shared.setdefault("attempts", {}).get(self.mode, 0)
        self.shared["attempts"][self.mode] = attempts + 1
        policy = copy.copy(base)
        if self.mode == "pick":
            policy.use_point_prompts = policy.use_conditioning_image = policy.clamp_gripper = False
        policy._conditioning_points = policy._conditioning_image = None
        policy.action_generator_seed = self.seed + 1000 * (self.mode == "pick") + attempts
        policy.reset()
        self.policy, self.points = policy, None
        if self.mode == "door":
            self.points = self._handle_points(obs)
        self.state = dict(point_found=self.points is not None, steps=0)

    def _handle_points(self, obs):
        pixels = None if self.pointer is None else self.pointer(obs, self.query)
        if pixels is None or len(pixels) == 0:
            return None
        points = pc.unproject(obs, pixels)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return None
        xy, inside = pc.project(obs, np.median(points, axis=0)[None])
        if not inside[0]:
            return None
        return {"door_handle": {pc.POINT_CAMERA: dict(points=xy.astype(np.float32), num_points=np.array([1]))}}

    def status(self):
        return dict(self.state)

    def action(self, obs):
        if self.policy is None:
            raise RuntimeError("MolmoBot skill not activated")
        model_input = {k: obs[k] for k in ("head_camera", "wrist_camera_l", "wrist_camera_r", "qpos")}
        model_input["task"] = self.instruction
        if self.mode == "door" and self.points is not None:
            # MolmoBot's input key; the content is our pointer's point (guard.ALLOWED)
            model_input["object_image_points"] = self.points
        self.state["steps"] += 1
        return self.policy.get_action(model_input)

    def cancel(self):
        self.policy = None


class Recover:
    """Open the grippers, back off along the robot's own x axis (`back_m`), then arms home."""

    def __init__(self, body, *, back_m: float = 0.3, release_steps: int = 10):
        self.body, self.back_m, self.release_steps = body, back_m, release_steps

    def activate(self, obs):
        self.steps, self.moved = 0, 0.0
        self.state = dict(done=False)

    def status(self):
        return dict(self.state)

    def action(self, obs):
        self.steps += 1
        if self.steps <= self.release_steps:
            return {g: np.array([GRIPPER_OPEN]) for g in GRIPPERS} | {"base": np.zeros(3)}
        if self.moved < self.back_m:
            self.moved += MAX_STEP_M / 2
            yaw = obs["pose_estimate"][2]
            back = -MAX_STEP_M / 2 * np.array([math.cos(yaw), math.sin(yaw)])
            return {g: np.array([GRIPPER_OPEN]) for g in GRIPPERS} | {"base": np.array([back[0], back[1], 0.0])}
        action, done = self.body.toward_home(obs)
        self.state["done"] = done
        return dict(action, base=np.zeros(3))

    def cancel(self):
        pass
