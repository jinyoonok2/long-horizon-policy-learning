"""Skills of the baseline system (PROJECT_PLAN, Planned system; decision 9).

Course runtime contract (`long_horizon.core`): a skill supplies actions only and never ends the task; the
supervisor switches skills. Each skill also reports its own estimates in `status()` (class D: the robot's own
judgement from its sensors). The rule supervisor reads them; a learned supervisor sees only its packet.

Inputs are `onboard.sensors.Observation` only. Base actions are planar moves in the map frame
(`{"base": [dx, dy, dyaw]}`); the rollout turns them into body motion (`Sensors.base_command`). Arm actions are
joint deltas and grippers absolute, as MolmoBot's command modes.

- Navigate: release, arms home, A* on the setup map from the pose estimate, sub-goal follower that stops for
  obstacles in head depth. A doorway with a leaf (state unknown in the map) is crossed straight along its normal:
  stop 0.8 m before the crossing, look whether it is passable, then drive through. Turns in place only with room
  to turn; obstacles it runs into go into its map; no progress -> `stuck`. With a local driver (`onboard.local_path`,
  NavDP) the way to a plain sub-goal comes from its path instead of the straight line; doorways stay as they are.
- Approach: find the target with a pointer, place it in 3D with head depth, drive to the standing pose measured
  at the chain hand-overs (`prepared/approach/geometry.json`), re-measuring while the target is in view.
- MolmoBotSkill: pretrained MolmoBot with its own prompts ("Pull the door open" / "Push the door open" with our
  handle point projected into the head camera; "Pick up the {object}" without points), sharing one loaded model.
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


def hold():
    return {"base": np.zeros(3)}


def open_grippers():
    return {g: np.array([GRIPPER_OPEN]) for g in GRIPPERS}


class Body:
    """What the robot knows about itself: the arm configuration at episode start is 'home' (arms tucked, as in
    every chain start)."""

    def __init__(self, first_obs):
        self.home = {g: np.asarray(first_obs["qpos"][g], dtype=float).copy() for g in ARMS}

    def toward_home(self, obs, tolerance: float = 0.03):
        action, done = open_grippers(), True
        for g in ARMS:
            error = self.home[g] - np.asarray(obs["qpos"][g], dtype=float)
            if np.abs(error).max() > tolerance:
                done = False
            action[g] = np.clip(error, -ARM_STEP_RAD, ARM_STEP_RAD)
        return action, done

    def home_error(self, obs) -> float:
        """Largest arm joint distance from home (rad)."""
        return max(float(np.abs(self.home[g] - np.asarray(obs["qpos"][g], dtype=float)).max()) for g in ARMS)


class Homing:
    """Release first (grippers open, arms still, base still), then arms home: a held handle or object is let go
    before the arms move. Arms that stop getting closer (`STALL_STEPS` without `STALL_RAD` of progress: held by a
    door leaf or furniture) end it: `blocked` when still more than `NEAR_RAD` off home. Without this the robot
    waited forever with no status (CPU door check 20261211: arms pushed 1.2-2.7 rad off home stayed there and
    navigation held still for 1,500 actions)."""

    STALL_STEPS, STALL_RAD, NEAR_RAD = 30, 0.01, 0.15

    def __init__(self, body, release_steps: int = 10):
        self.body, self.release_steps, self.steps = body, release_steps, 0
        self.done, self.blocked, self.best, self.since_best = False, False, np.inf, 0

    def action(self, obs):
        if self.done:
            return None
        self.steps += 1
        if self.steps <= self.release_steps:
            return dict(open_grippers(), base=np.zeros(3))
        action, done = self.body.toward_home(obs)
        error = self.body.home_error(obs)
        if error < self.best - self.STALL_RAD:
            self.best, self.since_best = error, 0
        else:
            self.since_best += 1
        if done or self.since_best >= self.STALL_STEPS:
            self.done, self.blocked = True, not done and error > self.NEAR_RAD
            return None
        return dict(action, base=np.zeros(3))


class Navigate:
    """Drive to the current goal (a map point from the runtime's memory) along A* sub-goals.

    Leafed doorways: a path crosses one where it passes the doorway's wall line between the opening's ends
    (`planner.doorway_span`; double doors are about 2 m wide). The robot stops `PRE_M` before the crossing, faces
    it, and looks whether it is passable. Turning in place needs `TURN_CLEARANCE_M` from mapped obstacles (the base
    box corners reach 0.47 m); closer, the robot first moves away from the nearest obstacle, then drives without
    turning (the base is holonomic). Blocked by something in head depth: inside a doorway's opening it is a
    closed door; elsewhere it goes into the map and the robot replans around it. No progress while driving, or
    too many replans: `stuck`, and the supervisor recovers (back off, arms home) and navigates again.

    Arms that cannot get home (`Homing.blocked`) are `stuck` too: the supervisor's recovery backs off first.

    status: arrived, door_closed (index into the planner's leafed doorways, else None), blocked_steps, no_path,
    replans, stuck, escapes, obstacles_added, arms_blocked."""

    PRE_M, POST_M, ARRIVE_M = 0.8, 0.9, 0.25
    EDGE_MARGIN_M = 0.45  # cross at least this far inside the opening's ends
    TURN_CLEARANCE_M = 0.5
    ESCAPE_STEPS = 15
    BLOCKED_STEPS_PER_REPLAN, MAX_REPLANS = 20, 3
    STUCK_WINDOW, STUCK_MOVE_M, STUCK_TURN_RAD = 40, 0.03, 0.03
    DOOR_BAND_M, MIN_HITS = 0.25, 30

    LOCAL_EVERY, LOCAL_AHEAD_M, LOCAL_MIN_M = 5, 0.4, 0.5  # local driver: new path every 5 steps, aim 0.4 m along it

    def __init__(self, planner, body, goal_fn, *, obstacle_m: float = 0.45, spacing_m: float = 0.75, local=None):
        self.planner, self.body, self.goal_fn, self.local = planner, body, goal_fn, local
        self.obstacle_m, self.spacing_m = obstacle_m, spacing_m
        self.doorways = planner.leafed_doorways()

    def activate(self, obs):
        self.homing, self.points, self.index = Homing(self.body), None, 0
        self.recent, self.escape_left, self.held_by_door = [], self.ESCAPE_STEPS, False
        self.local_path, self.local_age, self.local_index = None, 0, -1
        self.state = dict(arrived=False, door_closed=None, blocked_steps=0, no_path=False, replans=0, stuck=False,
                          escapes=0, obstacles_added=0, arms_blocked=False, local_steps=0)

    def status(self):
        return dict(self.state)

    def _local_target(self, obs, pose, target):
        """Where to drive now on the way to a plain sub-goal: the point `LOCAL_AHEAD_M` along the local driver's path (map
        frame), or the sub-goal itself (no driver, sub-goal near, or not in front: NavDP saw forward driving only)."""
        goal = pc.to_base(np.asarray([target[:2]]), pose)[0]
        distance = float(np.hypot(*goal))
        if self.local is None or distance < self.LOCAL_MIN_M or goal[0] < 0.5 * distance:
            self.local_path = None
            return target
        if self.local_path is None or self.local_index != self.index or self.local_age >= self.LOCAL_EVERY:
            self.local_path = pc.to_map(self.local.path(obs, goal), pose)
            self.local_age, self.local_index = 0, self.index
        self.local_age += 1
        reach = np.linalg.norm(self.local_path - pose[:2], axis=1)
        nearest = int(np.argmin(reach))
        ahead = np.nonzero(reach[nearest:] >= self.LOCAL_AHEAD_M)[0]
        if not len(ahead):  # a path that hardly moves gives no direction
            return target
        self.state["local_steps"] += 1
        return self.local_path[nearest + ahead[0]]

    def _door_frame(self, index):
        door = self.doorways[index]
        centre = self.planner.doorway_centre(door)
        normal = np.asarray(door.get("normal") or (1.0, 0.0), dtype=float)
        lo, hi = self.planner.doorway_span(index, door)
        return centre, normal, np.array([-normal[1], normal[0]]), lo, hi

    def _crossing(self, index, dense, pose):
        """(path index, point to look at, side the robot comes from, normal) where the path crosses this doorway,
        or None (no crossing, or the robot already stands in the doorway)."""
        centre, normal, tangent, lo, hi = self._door_frame(index)
        g, w = (dense - centre) @ normal, (dense - centre) @ tangent
        within = (w > -lo - 0.1) & (w < hi + 0.1)
        g_robot, w_robot = (pose[:2] - centre) @ normal, (pose[:2] - centre) @ tangent
        if abs(g_robot) < 0.3 and -lo - 0.1 < w_robot < hi + 0.1:
            return None  # already in the doorway
        flips = np.nonzero((np.sign(g[:-1]) != np.sign(g[1:])) & within[:-1] & within[1:])[0]
        if len(flips):
            k = int(flips[0])
        elif within[-1] and abs(g[-1]) < 0.3:  # the path ends in the doorway
            k = len(dense) - 1
        else:
            return None
        side = 1.0 if g_robot >= 0 else -1.0
        offset = float(np.clip(w[k], min(0.0, -(lo - self.EDGE_MARGIN_M)), max(0.0, hi - self.EDGE_MARGIN_M)))
        return k, centre + offset * tangent, side, normal

    def _plan(self, obs):
        goal = self.goal_fn(obs)
        pose = obs["pose_estimate"]
        path = None if goal is None else self.planner.plan(pose[:2], goal[:2])
        if path is None or len(path) < 2:
            self.state["no_path"], self.points = True, None
            return
        self.state["no_path"] = False
        self.goal = np.asarray(goal, dtype=float)
        dense = np.concatenate([np.linspace(a, b, 20) for a, b in zip(path[:-1], path[1:])])
        s_dense = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        goals = subgoals(path, self.spacing_m)
        s_goals = np.array([s_dense[np.argmin(np.linalg.norm(dense - g, axis=1))] for g in goals])
        points = [(s, g, None, None) for s, g in zip(s_goals, goals)]
        points[-1] = (np.inf, goals[-1], None, None)  # the goal stays last
        for i in range(len(self.doorways)):
            crossing = self._crossing(i, dense, pose)
            if crossing is None:
                continue
            k, look, side, normal = crossing
            s_k = s_dense[k]
            last = len(points) - 1
            points = [p for j, p in enumerate(points) if abs(p[0] - s_k) > 1.0 or j == last]
            points += [(s_k - 0.01, look + side * self.PRE_M * normal, i, look),
                       (s_k + 0.01, look - side * self.POST_M * normal, None, None)]
        points.sort(key=lambda p: p[0])
        self.points, self.index = [(p[1], p[2], p[3]) for p in points], 0

    def _guard_turn(self, pose, step, target):
        """Turning in place near an obstacle wedges the base (onboard smoke 7131139, house 1126): move away first,
        then drive without turning."""
        if abs(step[2]) < 1e-6 or self.planner.clearance(pose[:2]) >= self.TURN_CLEARANCE_M:
            if abs(step[2]) >= 1e-6:
                self.escape_left = self.ESCAPE_STEPS
            return step
        if self.escape_left > 0:
            away = self.planner.escape_direction(pose[:2])
            if away is not None:
                self.escape_left -= 1
                self.state["escapes"] += 1
                move = away * MAX_STEP_M * 0.6
                return np.array([move[0], move[1], 0.0])
        if target is None:
            return step  # facing a doorway from its check point: turn anyway
        move = planar_step(pose, target, face_motion=False)
        return np.array([move[0], move[1], 0.0])

    def _drive(self, pose, step):
        """Base command, with the no-progress check over the last `STUCK_WINDOW` driving steps."""
        if np.hypot(*step[:2]) > 1e-4 or abs(step[2]) > 1e-4:
            self.recent.append(np.asarray(pose, dtype=float).copy())
            del self.recent[:-self.STUCK_WINDOW]
            if len(self.recent) == self.STUCK_WINDOW:
                first, last = self.recent[0], self.recent[-1]
                if (np.hypot(*(last[:2] - first[:2])) < self.STUCK_MOVE_M
                        and abs(wrap(last[2] - first[2])) < self.STUCK_TURN_RAD):
                    self.state["stuck"] = True
                    return hold()
        else:
            self.recent.clear()
        return {"base": step}

    def _door_in_the_way(self, world_xy):
        """Index of the leafed doorway whose opening holds most of the blocking points, else None."""
        for i in range(len(self.doorways)):
            centre, normal, tangent, lo, hi = self._door_frame(i)
            g, w = (world_xy - centre) @ normal, (world_xy - centre) @ tangent
            inside = (np.abs(g) < self.DOOR_BAND_M) & (w > -lo - 0.1) & (w < hi + 0.1)
            if inside.mean() > 0.5:
                return i
        return None

    def _blocked(self, pose, hits):
        world = pc.to_map(hits[:, :2], pose)
        door = self._door_in_the_way(world)
        if door is not None:
            self.state["door_closed"], self.held_by_door = door, True
            return
        self.state["obstacles_added"] += self.planner.add_obstacles(world)
        self.state["replans"] += 1
        if self.state["replans"] > self.MAX_REPLANS:
            self.state["stuck"] = True
        else:
            self.points = None

    def action(self, obs):
        if self.homing is not None:
            act = self.homing.action(obs)
            if act is not None:
                return act
            if self.homing.blocked:
                self.state["arms_blocked"] = self.state["stuck"] = True
            self.homing = None
        if self.state["stuck"] or self.held_by_door:
            return hold()
        if self.points is None:
            self._plan(obs)
            if self.points is None:
                return hold()
        pose = obs["pose_estimate"]
        while self.index < len(self.points):
            target, check, look = self.points[self.index]
            if np.linalg.norm(target - pose[:2]) > 0.1:
                break
            if check is None:
                self.index += 1
                continue
            # At the check point before a leafed doorway: face the crossing, then look whether it is passable.
            facing = wrap(math.atan2(look[1] - pose[1], look[0] - pose[0]) - pose[2])
            if abs(facing) > 0.1:
                turn = np.array([0.0, 0.0, float(np.clip(facing, -MAX_TURN_RAD, MAX_TURN_RAD))])
                return self._drive(pose, self._guard_turn(pose, turn, None))
            if pc.passage_free(obs, look, pose):
                self.state["door_closed"] = None
                self.index += 1
                continue
            self.state["door_closed"] = check
            return hold()
        if self.index >= len(self.points):
            self.state["arrived"] = bool(np.linalg.norm(self.goal[:2] - pose[:2]) < self.ARRIVE_M)
            return hold()
        target, check, _ = self.points[self.index]
        if check is None and (self.index == 0 or self.points[self.index - 1][1] is None):  # not at or through a doorway
            target = self._local_target(obs, pose, target)
        step = self._guard_turn(pose, planar_step(pose, target), target)
        if np.hypot(*step[:2]) > 0:
            direction = pc.to_base(np.asarray([pose[:2] + step[:2]]), pose)[0]
            hits = pc.obstacle_points(obs, self.obstacle_m, direction=direction)
            if len(hits) >= self.MIN_HITS:
                self.state["blocked_steps"] += 1
                if self.state["blocked_steps"] % self.BLOCKED_STEPS_PER_REPLAN == 0:
                    self._blocked(pose, hits)
                return self._drive(pose, np.array([0.0, 0.0, 0.0]))
        self.state["blocked_steps"] = 0
        return self._drive(pose, step)

    def cancel(self):
        self.points = None


class PickStand:
    """Pick hand-over: `distance_m` from the object (horizontal, base centre to object), facing it."""

    def __init__(self, distance_m: float, tolerance_m: float, yaw_tolerance_rad: float):
        self.distance_m, self.tolerance_m, self.yaw_tolerance_rad = distance_m, tolerance_m, yaw_tolerance_rad

    def pose(self, target_xy, robot_pose, normal=None):
        d = np.asarray(target_xy, dtype=float)[:2] - np.asarray(robot_pose, dtype=float)[:2]
        yaw = math.atan2(d[1], d[0])
        stand = np.asarray(target_xy, dtype=float)[:2] - self.distance_m * np.array([math.cos(yaw), math.sin(yaw)])
        return np.array([stand[0], stand[1], yaw])

    def reached(self, goal, target_xy, robot_pose) -> bool:
        d = np.asarray(target_xy, dtype=float)[:2] - np.asarray(robot_pose, dtype=float)[:2]
        yaw_error = wrap(math.atan2(d[1], d[0]) - robot_pose[2])
        return abs(np.hypot(*d) - self.distance_m) < self.tolerance_m and abs(yaw_error) < self.yaw_tolerance_rad


class DoorStand:
    """Door hand-over: `distance_m` from the handle, `normal_angle_rad` off the door normal on the robot's side
    (on whichever side of the normal the robot already is), facing the handle. The normal comes from the setup
    map's doorway; no hinge side is needed."""

    def __init__(self, distance_m: float, normal_angle_rad: float, tolerance_m: float, yaw_tolerance_rad: float):
        self.distance_m, self.normal_angle_rad = distance_m, normal_angle_rad
        self.tolerance_m, self.yaw_tolerance_rad = tolerance_m, yaw_tolerance_rad
        self.fallback = PickStand(distance_m, tolerance_m, yaw_tolerance_rad)

    def pose(self, target_xy, robot_pose, normal=None):
        """`robot_pose` is the reference for the side and direction (the approach uses the pose at first sighting,
        so the goal does not flip while the robot moves)."""
        if normal is None:
            return self.fallback.pose(target_xy, robot_pose)
        handle = np.asarray(target_xy, dtype=float)[:2]
        rel = np.asarray(robot_pose, dtype=float)[:2] - handle
        n = np.asarray(normal, dtype=float)
        n = n if rel @ n >= 0 else -n
        wall = np.array([-n[1], n[0]])
        side = 1.0 if rel @ wall >= 0 else -1.0
        a = self.normal_angle_rad
        stand = handle + self.distance_m * (math.cos(a) * n + side * math.sin(a) * wall)
        return np.array([stand[0], stand[1], math.atan2(handle[1] - stand[1], handle[0] - stand[0])])

    def reached(self, goal, target_xy, robot_pose) -> bool:
        position = np.linalg.norm(goal[:2] - np.asarray(robot_pose, dtype=float)[:2])
        d = np.asarray(target_xy, dtype=float)[:2] - np.asarray(robot_pose, dtype=float)[:2]
        facing = abs(wrap(math.atan2(d[1], d[0]) - robot_pose[2]))
        return position < max(self.tolerance_m, 0.1) and facing < self.yaw_tolerance_rad


class Approach:
    """status: found, target_map (x y z), at_pose, scanned_rad, stalled (hardly moved for `STALL_STEPS`), detours,
    sides (new standing poses taken).
    `rule_fn()` gives the standing rule now (for doors it depends on push or pull, which the supervisor may change on the
    way); `normal_fn(target_xy)` gives the doorway normal from the setup map.

    Farther than `PATH_M` from the standing pose the robot follows A* on its map (`planner`) and looks as far ahead as
    navigation does; something in the way that the map lacks is added to it and the robot goes around. So is something it
    touches without seeing it (house 1013: a bag on the floor, hidden by the base, held it 2.5 m from the object). A
    robot that cannot get nearer but stands within `NEAR_M` of the pose and faces the target counts as there: furniture
    often keeps the base a little farther away than in the expert's data. A pick may start from any side: the robot goes
    to the nearest one that is free on its map (house 10: the side it first saw the cup from is the table itself), and held
    up at the right distance beside the planned pose it takes the pose on its own side."""

    STALL_STEPS, STALL_M, STALL_RAD = 60, 0.05, 0.15
    PATH_M, NEAR_M, NEAR_RAD, VIEW_RAD = 0.6, 0.3, 0.35, 0.6
    BLOCKED_STEPS, TOUCH_STEPS, TOUCH_M, MAX_DETOURS, MAX_SIDES = 10, 25, 0.45, 5, 2

    def __init__(self, pointer, query: str, rule_fn, body, *, normal_fn=None, remeasure: int = 10, planner=None):
        self.pointer, self.query, self.rule_fn, self.body = pointer, query, rule_fn, body
        self.normal_fn, self.remeasure, self.planner = normal_fn, remeasure, planner

    def activate(self, obs):
        if self.pointer is None:
            raise RuntimeError("Approach needs a pointer (level O2: DiagnosticPointer; level R: learned pointer)")
        self.rule = self.rule_fn()
        self.target, self.steps, self.scanned, self.homing = None, 0, 0.0, Homing(self.body)
        self.anchor = None  # robot pose when the target was first seen: fixes the side of the standing pose
        self.recent, self.path, self.path_goal, self.blocked, self.side_for = [], None, None, 0, None
        self.state = dict(found=False, target_map=None, at_pose=False, scanned_rad=0.0, arms_blocked=False,
                          stalled=False, detours=0, sides=0)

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
        if self.homing is not None:
            act = self.homing.action(obs)
            if act is not None:
                return act
            self.state["arms_blocked"] = self.homing.blocked  # recorded; the approach goes on
            self.homing = None
        pose = obs["pose_estimate"]
        if self.target is None or (self.steps % self.remeasure == 0 and self._in_view(pose)):
            measured = self._measure(obs)
            if measured is not None:
                self.target = measured
        self.steps += 1
        if self.target is None:  # look around in place
            self.scanned += MAX_TURN_RAD
            self.state["scanned_rad"] = self.scanned
            return {"base": np.array([0.0, 0.0, MAX_TURN_RAD])}
        if self.anchor is None:
            self.anchor = np.asarray(pose, dtype=float).copy()
        normal = None if self.normal_fn is None else self.normal_fn(self.target[:2])
        self.state.update(found=True, target_map=self.target.tolist())
        rule = self.rule_fn()
        if rule is not self.rule:  # push/pull changed: another standing pose
            self.rule, self.path = rule, None
            self.recent.clear()
        self._choose_side(pose)
        goal = self.rule.pose(self.target, self.anchor, normal)
        self.state["goal"] = goal.tolist()
        distance = float(np.linalg.norm(goal[:2] - pose[:2]))
        self._watch_progress(pose)
        facing = abs(wrap(math.atan2(self.target[1] - pose[1], self.target[0] - pose[0]) - pose[2]))
        near = distance < self.NEAR_M and facing < self.NEAR_RAD
        if (near and self.state["stalled"]) or self.rule.reached(goal, self.target, pose):
            self.state.update(at_pose=True, stalled=False)
            return hold()
        self.state["at_pose"] = False
        reach = float(np.linalg.norm(self.target[:2] - pose[:2]))
        if (not near and self._still(self.TOUCH_STEPS) and abs(reach - self.rule.distance_m) < self.NEAR_M
                and self.state["sides"] < self.MAX_SIDES):
            self.anchor, self.path = np.asarray(pose, dtype=float).copy(), None
            self.state["sides"] += 1
            self.recent.clear()
            return hold()
        waypoint = self._waypoint(pose, goal, distance)
        if waypoint is not None:
            step = planar_step(pose, waypoint, face_motion=self.planner.clearance(pose[:2]) >= Navigate.TURN_CLEARANCE_M)
        else:
            far = distance > 1.0  # short moves: holonomic, no turning around
            step = planar_step(pose, goal[:2], goal[2], face_motion=far, speed=MAX_STEP_M if far else 0.03)
        if np.hypot(*step[:2]) > 1e-3:
            toward = pc.to_base(np.asarray([pose[:2] + step[:2]]), pose)[0]
            driving = self.planner is not None and distance > self.PATH_M
            hits = pc.obstacle_points(obs, *((0.45, pc.ROBOT_HALF_WIDTH_M) if driving else (0.2, 0.3)), direction=toward)
            seen = toward[0] > 0 and len(hits) >= Navigate.MIN_HITS
            self.blocked = self.blocked + 1 if seen else 0
            touched = driving and not seen and self._still(self.TOUCH_STEPS)
            if driving and self.state["detours"] < self.MAX_DETOURS and (self.blocked >= self.BLOCKED_STEPS or touched):
                u = toward / np.linalg.norm(toward)
                ahead = self.TOUCH_M * u + np.linspace(-0.2, 0.2, 9)[:, None] * np.array([-u[1], u[0]])
                self.planner.add_obstacles(pc.to_map(ahead if touched else hits[:, :2], pose))
                self.state["detours"] += 1
                self.path, self.blocked, self.side_for = None, 0, None
                self.recent.clear()
            if seen:
                return {"base": np.array([0.0, 0.0, step[2]])}
        return {"base": step}

    def _choose_side(self, pose):
        """Pick only: stand on the free side of the target that is nearest to drive to. Chosen again when the target turns
        out to be elsewhere or the map has changed; a robot already at the right distance stays on its side."""
        if self.planner is None or not isinstance(self.rule, PickStand):
            return
        if self.side_for is not None and np.linalg.norm(self.target[:2] - self.side_for) < 0.25:
            return
        self.side_for = self.target[:2].copy()
        reach = float(np.linalg.norm(self.target[:2] - pose[:2]))
        point = pose[:2] if abs(reach - self.rule.distance_m) < self.NEAR_M else \
            self.planner.free_side(self.target[:2], pose[:2], self.rule.distance_m)
        if point is not None:  # none free on the map: keep the side of the first sighting
            self.anchor[:2], self.path = point[:2], None

    def _in_view(self, pose) -> bool:
        """Is the remembered target ahead? On a detour it is not, and the pointer would pick something else."""
        bearing = math.atan2(self.target[1] - pose[1], self.target[0] - pose[0])
        return abs(wrap(bearing - pose[2])) < self.VIEW_RAD

    def _waypoint(self, pose, goal, distance):
        """Next point of the A* path to the standing pose, or None: near, no planner or no path (then straight)."""
        if self.planner is None or distance <= self.PATH_M:
            self.path = None
            return None
        if self.path is None or np.linalg.norm(goal[:2] - self.path_goal) > 0.25:
            path = self.planner.plan(pose[:2], goal[:2])
            self.path = [] if path is None else list(subgoals(path, 0.5))
            self.path_goal = goal[:2].copy()
        while self.path and np.linalg.norm(self.path[0] - pose[:2]) < 0.15:
            self.path.pop(0)
        return self.path[0] if self.path else None

    def _watch_progress(self, pose):
        self.recent.append(np.asarray(pose, dtype=float).copy())
        del self.recent[:-self.STALL_STEPS]
        self.state["stalled"] = self._still(self.STALL_STEPS)

    def _still(self, steps) -> bool:
        """Hardly any movement or turning over the last `steps` steps."""
        if len(self.recent) < steps:
            return False
        moved = np.array(self.recent[-steps:]) - self.recent[-1]
        turned = np.abs(np.arctan2(np.sin(moved[:, 2]), np.cos(moved[:, 2]))).max()
        return bool(turned < self.STALL_RAD and np.linalg.norm(moved[:, :2], axis=1).max() < self.STALL_M)

    def cancel(self):
        pass


class MolmoBotSkill:
    """Pretrained MolmoBot. mode "door": point prompt + conditioning image (its door+open configuration), with the
    handle point from our pointer, located in 3D with head depth and projected into the head camera.
    mode "pick": no point, no conditioning image, unclamped gripper (its pick configuration).
    `prompt_fn()` gives MolmoBot's own task text at activation (its training prompts, not the chain instruction)."""

    def __init__(self, shared: dict, mode: str, prompt_fn, *, pointer=None, query=None, seed: int = 0):
        if mode not in ("door", "pick"):
            raise ValueError(mode)
        self.shared, self.mode, self.prompt_fn = shared, mode, prompt_fn
        self.pointer, self.query, self.seed = pointer, query, seed
        self.policy = None

    def activate(self, obs):
        base = self.shared.get("molmobot")
        if base is None:
            raise RuntimeError("MolmoBot is not loaded (GPU run needed)")
        attempts = self.shared.setdefault("attempts", {}).get(self.mode, 0)
        self.shared["attempts"][self.mode] = attempts + 1
        policy = copy.copy(base)
        if self.mode == "pick":
            policy.use_point_prompts = policy.use_conditioning_image = policy.clamp_gripper = False
        policy._conditioning_points = policy._conditioning_image = None
        policy.action_generator_seed = self.seed + 1000 * (self.mode == "pick") + attempts
        policy.reset()
        self.policy, self.points, self.prompt = policy, None, self.prompt_fn()
        if self.mode == "door":
            self.points = self._handle_points(obs)
        self.state = dict(point_found=self.points is not None, steps=0, prompt=self.prompt)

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
        model_input["task"] = self.prompt
        if self.mode == "door" and self.points is not None:
            # MolmoBot's input key; the content is our pointer's point (guard.ALLOWED)
            model_input["object_image_points"] = self.points
        self.state["steps"] += 1
        return self.policy.get_action(model_input)

    def cancel(self):
        self.policy = None


class Recover:
    """Open the grippers, back off along the robot's own heading (`back_m`), then arms home (`Homing` without its
    release: done also when the arms stop getting closer, `arms_blocked` then)."""

    def __init__(self, body, *, back_m: float = 0.3, release_steps: int = 10):
        self.body, self.back_m, self.release_steps = body, back_m, release_steps

    def activate(self, obs):
        self.steps, self.moved, self.homing = 0, 0.0, Homing(self.body, release_steps=0)
        self.state = dict(done=False, arms_blocked=False)

    def status(self):
        return dict(self.state)

    def action(self, obs):
        self.steps += 1
        if self.steps <= self.release_steps:
            return dict(open_grippers(), base=np.zeros(3))
        if self.moved < self.back_m:
            self.moved += MAX_STEP_M / 2
            yaw = obs["pose_estimate"][2]
            back = -MAX_STEP_M / 2 * np.array([math.cos(yaw), math.sin(yaw)])
            return dict(open_grippers(), base=np.array([back[0], back[1], 0.0]))
        act = self.homing.action(obs)
        if act is None:
            self.state.update(done=True, arms_blocked=self.homing.blocked)
            return dict(open_grippers(), base=np.zeros(3))
        return act

    def cancel(self):
        pass
