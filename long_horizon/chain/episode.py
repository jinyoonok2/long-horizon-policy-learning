"""Run one chain episode: navigate -> open the door -> traverse to the object -> pick it up.

    python -m long_horizon.chain.episode --chain CHAIN.json --arm teacher --output DIR [--perturb offset]

Reuses the door task's navigation, opening and recovery skills. New pieces: a scripted traverse
(release the handle, arms home, straight through the doorway, then to the pick pose), a pick skill
that reuses the loaded MolmoBot weights in its pick configuration, simulator truth for the object,
a privileged teacher for data, and a fixed schedule baseline.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np

from ..core.contracts import CONTINUE, FINISH, IDLE, STOP, Decision, Goal, StepResult
from ..core.runtime import run
from ..dataset.recorder import EpisodeRecorder, plain
from ..environment import COLLISION_LIMIT, DoorTruth
from ..skills import door_factories
from ..skills.clearance import choose_offset, target_free
from ..skills.navigate import AStarNavigation
from ..tasks.nav_open_pick import TASK

GRIPPER_OPEN = -100.
LIFT_M = .05
AT_POSE_M, AT_POSE_RAD = .08, .15
HOLD_DAMPING = 200.


LATERAL = (0., .15, -.15, .3, -.3, .45, -.45)


def plan_through(task, chain, start, fallback, pick_pose):
    """Pre-door point and waypoint that clear the opened leaf where it actually is now (full-robot probe,
    no contact allowed except moving off an initial touch). Falls back to the case's points."""
    import math
    from navigation_opening.start_sampling import collision_probe
    from long_horizon.skills.clearance import clear
    probe = collision_probe(task)
    centre = np.asarray(chain["door_centre"], dtype=float)
    yaw = float(chain["waypoint"][2])
    normal = np.array([math.cos(yaw), math.sin(yaw)])
    along = np.array([normal[1], -normal[0]])
    for lateral in LATERAL:
        pre = np.r_[centre + lateral * along - .8 * normal, yaw]
        if not probe(pre):
            continue
        for d in np.arange(.9, 1.71, .1):
            way = np.r_[centre + lateral * along + d * normal, yaw]
            if not probe(way) or not clear(start, [pre, way], probe):
                continue
            if chain.get("pick_route_mode") != "astar" and not clear(way, [pick_pose], probe):
                continue
            return [pre, way]
    return list(fallback)


def plan_final(task, door_target, start, goal, cache):
    """Pose waypoints from the doorway waypoint to the pick pose on the native A* grid (~0.3 m apart, heading
    along the path, the pick pose last); None when the grid has no route."""
    import math
    from navigation_opening.native import AStarExecutor
    try:
        planner = cache.get("planner") or AStarExecutor(task, door_target, goal, planner=None).planner
        cache["planner"] = planner
    except (RuntimeError, ValueError):
        return None

    def cell(xy, tol=.25):
        d = planner.get_discrete_location(np.r_[xy, 0.])
        if d is None:
            return None
        back = planner.map.pos_px_to_m(np.array([d]) * planner.downscale)[0, :2]
        return tuple(d) if np.linalg.norm(back - np.asarray(xy)) <= tol else None

    a, b = cell(start[:2]), cell(goal[:2])
    if a is None or b is None:
        return None
    path = planner._compute_plan(a, b)
    if path is None or not len(path):
        return None
    points, last = [], np.asarray(start[:2], dtype=float)
    for xy in np.asarray(path, dtype=float)[:, :2]:
        if np.linalg.norm(xy - last) >= .3:
            points.append(np.r_[xy, math.atan2(xy[1] - last[1], xy[0] - last[0])])
            last = xy
    return points + [np.asarray(goal, dtype=float)]


class Traverse:
    """Scripted: open both grippers, bring arms and torso home, drive straight through the
    doorway (pre-door point, then the waypoint inside the next room), then to the pick pose."""

    def __init__(self, task, home, chain, door_target, *, release_actions=10, home_actions=180,
                 max_joint_step=.1, tolerance=.05, cache=None):
        self.task, self.chain, self.door_target = task, chain, door_target
        self.home = {k: np.asarray(v, dtype=float) for k, v in home.items()}
        self.release_actions, self.home_actions = release_actions, home_actions
        self.max_joint_step, self.tolerance = max_joint_step, tolerance
        self.points = [np.asarray(chain["traverse_pre"], dtype=float), np.asarray(chain["waypoint"], dtype=float)]
        self.pick_pose = np.asarray(chain["pick_pose"], dtype=float)
        self.cache = cache if cache is not None else {}
        self.phase = None

    def activate(self, observation):
        self.phase, self.count, self.index, self.final = "release", 0, 0, None
        # Door holder: the opened leaf is heavily damped from here on, so it stays where MolmoBot left it
        # instead of swinging (the scene hinges have damping 0.1 and no spring).
        model = self.task.env.mj_model
        model.dof_damping[model.jnt_dofadr[self.task.door_object.get_hinge_joint_index()]] = HOLD_DAMPING

    def _pose(self):
        from navigation_opening.native import base_xyyaw
        return base_xyyaw(self.task)

    def _near(self, pose, goal, m=.03, rad=.05):
        from navigation_opening.native import angle_delta
        return np.linalg.norm(pose[:2] - goal[:2]) <= m and abs(angle_delta(goal[2], pose[2])) <= rad

    def action(self, observation):
        from navigation_opening.native import relative_base_action
        if self.phase is None:
            raise RuntimeError("Traverse not activated")
        view = self.task.env.robots[0].robot_view
        qpos = {a: np.asarray(view.get_move_group(a).joint_pos) for a in ("left_arm", "right_arm")}
        pose = self._pose()
        self.count += 1
        command = dict(left_gripper=np.array([GRIPPER_OPEN]), right_gripper=np.array([GRIPPER_OPEN]), base=np.zeros(3))
        if self.phase == "release" and self.count > self.release_actions:
            self.phase, self.count = "home", 0
        if self.phase == "home":
            error = max(np.abs(self.home[a] - qpos[a]).max() for a in ("left_arm", "right_arm"))
            if error < self.tolerance or self.count > self.home_actions:
                self.phase, self.count = "through", 0
                # Arms are home: plan the way through against the leaf as it is now.
                self.points = plan_through(self.task, self.chain, pose, self.points, self.pick_pose)
            else:
                for arm in ("left_arm", "right_arm"):
                    command[arm] = np.clip(self.home[arm] - qpos[arm], -self.max_joint_step, self.max_joint_step)
                command["torso"] = np.array([self.home["torso"][1]])
                return command
        if self.phase == "through":
            while self.index < len(self.points) and self._near(pose, self.points[self.index]):
                self.index += 1
            if self.index < len(self.points):
                command["base"] = relative_base_action(pose, self.points[self.index])["base"]
                return command
            self.phase = "final"
            # The A* executor stalled mid-room in the first runs; follow the grid route point by point instead.
            route = plan_final(self.task, self.door_target, pose, self.pick_pose, self.cache) \
                if self.chain.get("pick_route_mode") == "astar" else None
            self.final, self.final_index = route or [self.pick_pose], 0
        if self.phase == "final":
            if self._near(pose, self.pick_pose):
                self.phase = "hold"
                return command
            while (self.final_index < len(self.final) - 1
                   and np.linalg.norm(pose[:2] - self.final[self.final_index][:2]) <= .1):
                self.final_index += 1
            command["base"] = relative_base_action(pose, self.final[self.final_index])["base"]
        return command

    def cancel(self):
        self.phase, self.final = None, None


class Pick:
    """Pretrained MolmoBot in its pick configuration (no point prompt, no conditioning image,
    unclamped gripper), sharing the weights already loaded for opening."""

    def __init__(self, task, prompt, seed, opening_cache):
        self.task, self.prompt, self.seed, self.opening_cache = task, prompt, seed, opening_cache
        self.policy, self.attempts = None, 0

    def activate(self, observation):
        from molmo_spaces.tasks.task import BaseMujocoTask
        from navigation_opening.native import assert_same_physics, physics_identity
        door = self.opening_cache.get("executor")
        if door is None or door.policy is None:
            raise RuntimeError("Pick reuses the MolmoBot weights loaded by opening; open first")
        before = physics_identity(self.task)
        policy = copy.copy(door.policy)
        policy.use_point_prompts, policy.use_conditioning_image, policy.clamp_gripper = False, False, False
        policy._conditioning_points = policy._conditioning_image = None
        policy.action_generator_seed = self.seed + 1000 + self.attempts
        self.attempts += 1
        policy.reset()
        BaseMujocoTask.register_policy(self.task, policy)
        assert_same_physics(before, physics_identity(self.task))
        self.policy = policy

    def action(self, observation):
        if self.policy is None:
            raise RuntimeError("Pick not activated")
        return self.policy.get_action(dict(observation, task=self.prompt))

    def cancel(self):
        self.policy = None


class ChainTruth(DoorTruth):
    """Door truth plus the target object: lift, contacts and the robot's progress to the pick pose."""

    def __init__(self, sim_task, case, home, chain, goal=None):
        super().__init__(sim_task, case, home, goal)
        model, data = sim_task.env.mj_model, sim_task.env.mj_datas[0]
        self.chain = chain
        self.object = model.body(chain["object"]).id
        self.z0 = float(data.xpos[self.object][2])
        self.pick_pose = np.asarray(chain["pick_pose"], dtype=float)
        centre, way = np.asarray(chain["door_centre"]), np.asarray(chain["waypoint"][:2])
        self.door_centre, self.normal = centre, (way - centre) / np.linalg.norm(way - centre)
        self.robot_bodies = {b for b in range(model.nbody) if (model.body(b).name or "").startswith("robot_0")}
        self.object_bodies = {b for b in range(model.nbody) if self._under(model, b, self.object)}

    @staticmethod
    def _under(model, body, root):
        while body > 0:
            if body == root:
                return True
            body = int(model.body_parentid[body])
        return False

    def read(self):
        from navigation_opening.native import angle_delta
        out = super().read()
        model, data = self.task.env.mj_model, self.task.env.mj_datas[0]
        lift = float(data.xpos[self.object][2] - self.z0)
        robot = other = False
        for c in data.contact[:data.ncon]:
            if c.dist > 0:
                continue
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            for mine, theirs in ((b1, b2), (b2, b1)):
                if mine in self.object_bodies and theirs not in self.object_bodies:
                    robot |= theirs in self.robot_bodies
                    other |= theirs not in self.robot_bodies
        pose = np.asarray(out["base"], dtype=float)
        out.update(object_lift_m=lift, object_robot_contact=bool(robot), object_other_contact=bool(other),
                   picked=bool(lift >= LIFT_M and robot and not other),
                   through_door=bool(np.dot(pose[:2] - self.door_centre, self.normal) > .4),
                   at_pick_pose=bool(np.linalg.norm(pose[:2] - self.pick_pose[:2]) <= AT_POSE_M
                                     and abs(angle_delta(self.pick_pose[2], pose[2])) <= AT_POSE_RAD))
        return out


class ChainTeacher:
    """Privileged scripted supervisor for data collection. Never report as learned performance."""
    model_called, privileged = False, True

    def __init__(self, monitor, *, opening_actions=400, pick_actions=400, recoveries=2, dwell=3,
                 accept_goal=False, profile="chain_teacher"):
        self.monitor, self.profile, self.dwell, self.recoveries = monitor, profile, dwell, recoveries
        self.opening_queries, self.pick_queries, self.accept_goal = opening_actions // 5, pick_actions // 5, accept_goal
        self.skill, self.queries, self.hold, self.recovered, self.first_opening = IDLE, 0, 0, 0, True

    def choose(self, packet):
        skill = packet["current_skill"]
        if skill != self.skill:
            if skill == "recover":
                self.recovered += 1
            if skill == "open":
                self.first_opening = False
            self.skill, self.queries, self.hold = skill, 0, 0
        self.queries += 1
        state = self.monitor()
        if skill == IDLE:
            return Decision("navigate")
        if skill == "navigate":
            ready = state["ready"] or (self.accept_goal and self.first_opening and state["at_goal"])
            self.hold = self.hold + 1 if ready else 0
            return Decision("open" if self.hold > self.dwell else CONTINUE)
        if skill == "open":
            self.hold = self.hold + 1 if state["success"] else 0
            if self.hold:
                return Decision("traverse" if self.hold > self.dwell else CONTINUE)
            if self.queries <= self.opening_queries:
                return Decision(CONTINUE)
            return Decision("recover" if self.recovered < self.recoveries else STOP)
        if skill == "recover":
            return Decision("navigate" if state["recovered"] else CONTINUE)
        if skill == "traverse":
            self.hold = self.hold + 1 if state["at_pick_pose"] else 0
            return Decision("pick" if self.hold > self.dwell else CONTINUE)
        if skill == "pick":
            self.hold = self.hold + 1 if state["picked"] else 0
            if self.hold:
                return Decision(FINISH if self.hold > self.dwell else CONTINUE)
            return Decision(CONTINUE if self.queries <= self.pick_queries else STOP)
        return Decision(STOP)


class ChainSchedule:
    """Fixed baseline without success knowledge: open on arrival, traverse after a set time,
    pick when the traverse reaches its pose, finish after a set time. Never recovers."""
    model_called, privileged, profile = False, "navigation_arrival_only", "chain_schedule"

    def __init__(self, monitor, *, opening_actions=400, pick_actions=300):
        self.monitor, self.opening_queries, self.pick_queries = monitor, opening_actions // 5, pick_actions // 5
        self.skill, self.queries = IDLE, 0

    def choose(self, packet):
        skill = packet["current_skill"]
        if skill != self.skill:
            self.skill, self.queries = skill, 0
        self.queries += 1
        state = self.monitor()
        if skill == IDLE:
            return Decision("navigate")
        if skill == "navigate":
            return Decision("open" if state.get("arrival_at_goal", state["at_goal"]) else CONTINUE)
        if skill == "open":
            return Decision(CONTINUE if self.queries <= self.opening_queries else "traverse")
        if skill == "traverse":
            return Decision("pick" if state["at_pick_pose"] else CONTINUE)
        if skill == "pick":
            return Decision(CONTINUE if self.queries <= self.pick_queries else FINISH)
        return Decision(STOP)


def chain_score(result, final, ever):
    claimed = bool(result["claimed_complete"])
    used = result["activations"]
    return dict(claimed_complete=claimed, technical_error=result["status"] == "error",
                door_opened_ever=bool(ever["door"]), through_door_ever=bool(ever["through"]),
                reached_pick_pose_ever=bool(ever["at_pick"]), picked_ever=bool(ever["picked"]),
                picked_final=bool(final["picked"]), object_lift_m=float(final["object_lift_m"]),
                full_success=bool(claimed and final["picked"]), false_finish=bool(claimed and not final["picked"]),
                missed_finish=bool(final["picked"] and not claimed and result["status"] != "error"),
                recovered_success=bool(claimed and final["picked"] and used.get("recover", 0)),
                recoveries=int(used.get("recover", 0)), invalid_decisions=result["invalid_decisions"])


def run_chain(chain_path, checkpoint, output, make_supervisor, *, goal_offset=None, label="chain", source_root=None,
              seed_offset=0):
    import torch
    from navigation_opening.missions import digest, load, save
    from navigation_opening.native import load_native_task, physics_identity, select_allocated_egl_device
    from navigation_opening.sequences.environment import nonmutating
    chain = json.loads(Path(chain_path).read_text())
    if chain.get("state") != "ready":
        raise ValueError("Chain case is not ready")
    case_path = chain["source_case"]
    case, episode_path = load(case_path)
    # A repeat of the same case with different simulator and MolmoBot sampling seeds.
    case = dict(case, seed=int(case["seed"]) + int(seed_offset))
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    root = Path(source_root or Path(__file__).resolve().parents[2])
    for name, key in (("MolmoBot", "molmobot_commit"), ("molmospaces", "molmospaces_commit")):
        actual = subprocess.check_output(["git", "-C", str(root / name), "rev-parse", "HEAD"], text=True).strip()
        if actual != case["upstream"][key]:
            raise ValueError("Pinned native dependency changed: " + name)
    for seeder in (random.seed, np.random.seed, torch.manual_seed):
        seeder(case["seed"])
    device = select_allocated_egl_device()
    output.mkdir(parents=True, exist_ok=False)
    save(output / "status.json", dict(state="loading"))
    sampler = recorder = None
    began = time.perf_counter()
    try:
        sampler, sim, observation = load_native_task(case, episode_path, output / "native", TASK.total_actions + 1)
        view = sim.env.robots[0].robot_view
        home = {k: np.asarray(view.get_move_group(k).joint_pos, dtype=float).copy() for k in ("left_arm", "right_arm", "torso")}
        approach = np.asarray(case["approach_pose"], dtype=float)
        route = None
        if "navigation_plan" in case:
            route = json.loads((Path(case_path).resolve().parent / case["navigation_plan"]["path"]).read_text())
        goal = applied_offset = None
        if goal_offset is not None:
            before = np.asarray(route["pose_waypoints"][-2], dtype=float) if route else None
            goal, applied_offset = choose_offset(approach, goal_offset, target_free(sim, case["target"]), before)
        truth = ChainTruth(sim, case, home, chain, goal)
        factories = door_factories(sim, case, checkpoint, home, route)
        offset_factories = door_factories(sim, case, checkpoint, home, route, approach=goal)
        legs, traverse_cache = dict(count=0), {}
        # door_factories keeps one opening cache per factory set; pick needs the one actually used.
        opening = dict(cache=None)

        def navigate():
            legs["count"] += 1
            return (offset_factories if goal is not None and legs["count"] == 1 else factories)["navigate"]()

        def open_skill():
            skill = factories["open"]()
            opening["cache"] = skill.cache
            return skill

        prompt = chain["instruction"]
        skills = dict(factories, navigate=navigate, open=open_skill,
                      traverse=lambda: Traverse(sim, home, chain, case["target"], cache=traverse_cache),
                      pick=lambda: Pick(sim, prompt, case["seed"], opening["cache"] or {}))
        recorder = EpisodeRecorder(output)
        supervisor = make_supervisor(truth.read)
        receipt = dict(task=TASK.name, label=label, chain_path=str(Path(chain_path).resolve()), chain_sha256=digest(chain_path),
                       case_path=str(Path(case_path).resolve()), house=case["house_index"], door_instruction=case["instruction"],
                       pick_instruction=prompt, object=chain["object"], goal_offset=goal_offset, applied_offset=applied_offset,
                       supervisor=supervisor.profile, model_called=supervisor.model_called,
                       privileged_supervisor=bool(supervisor.privileged), device=device, checkpoint=str(checkpoint),
                       navigation="assisted A* (map and pose)", opening="pretrained MolmoBot, simulator-derived point",
                       traverse="scripted: release, arms home, straight through the doorway, then to the pick pose",
                       pick="pretrained MolmoBot pick configuration, same weights",
                       source_sha256={str(p.relative_to(Path(__file__).parents[1])): digest(p)
                                      for p in sorted(Path(__file__).parents[1].rglob("*.py"))})
        save(output / "receipt.json", plain(receipt))
        counter = dict(actions=0, blocked=0)
        ever = dict(door=False, through=False, at_pick=False, picked=False)

        def record(skill):
            value = truth.read()
            ever["door"] |= value["success"]
            ever["through"] |= value["through_door"]
            ever["at_pick"] |= value["at_pick_pose"]
            ever["picked"] |= value["picked"]
            counter["blocked"] = counter["blocked"] + 1 if value["outside_contacts"] and skill == "navigate" else 0
            recorder.state(counter["actions"], skill, value, physics_identity(sim)[:3])

        def advance(action, skill):
            recorder.command(counter["actions"], skill, action)
            observations, _, terminated, truncated, _ = sim.step(action)
            counter["actions"] += 1
            record(skill)
            recorder.observe(observations[0], physics_identity(sim)[3])
            return StepResult(observations[0], bool(any(terminated)), bool(any(truncated)))

        record("idle")
        recorder.observe(observation, physics_identity(sim)[3])
        save(output / "status.json", dict(state="running"))
        result = run(TASK, Goal(f"{case['instruction']}, go through, and {prompt[0].lower()}{prompt[1:]}",
                                f"the door, then the {chain['object_words']}"),
                     observation, supervisor, skills, advance, guard=lambda callback: nonmutating(sim, callback),
                     safety_abort=lambda skill: counter["blocked"] >= COLLISION_LIMIT,
                     on_query=recorder.query, event_sink=recorder.event)
        result["evaluation"] = chain_score(result, truth.read(), ever)
        result.update(elapsed_seconds=time.perf_counter() - began, label=label)
        save(output / "result.json", plain(result))
        save(output / "status.json", dict(state="technical_error" if result["status"] == "error" else "complete",
                                          control_status=result["status"], reason=result["reason"]))
        return result
    except BaseException as error:
        save(output / "status.json", dict(state="technical_error", error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        if recorder is not None:
            recorder.close()
        if sampler is not None:
            sampler.close()


class ChainArrivalHandoff:
    """Qwen arm wrapper: the two driving skills report their own arrival (navigate -> open at the door,
    traverse -> pick at the pick pose), as in the door study; Qwen makes every other decision."""
    privileged = "navigation_arrival_only"

    def __init__(self, inner, monitor):
        from ..supervisor.scripted import ArrivalHandoff
        self.door = ArrivalHandoff(inner, monitor)
        self.inner, self.monitor = inner, monitor
        self.profile = inner.profile + "+arrival_handoff"
        self.model_called = inner.model_called

    def choose(self, packet):
        if packet["current_skill"] == "traverse":
            return Decision("pick" if self.monitor()["at_pick_pose"] else CONTINUE)
        return self.door.choose(packet)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chain", required=True)
    p.add_argument("--checkpoint", default="/bigtemp/xna8aw/long-horizon-policy-learning/artifacts/models/pretrained/molmobot_rby1_multitask")
    p.add_argument("--output", required=True)
    p.add_argument("--arm", choices=("teacher", "offset", "schedule", "qwen"), default="teacher")
    p.add_argument("--perturb", choices=("none", "offset"), default="none")
    p.add_argument("--model", help="qwen arm: served model name")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--goal-offset", type=float, nargs=3, default=(-.45, .35, .6))
    a = p.parse_args()

    def supervisor(truth):
        if a.arm == "qwen":
            from ..supervisor.qwen import QwenSupervisor
            return ChainArrivalHandoff(QwenSupervisor(TASK, a.model, a.base_url), truth)
        if a.arm == "schedule":
            return ChainSchedule(truth)
        return ChainTeacher(truth, accept_goal=a.arm == "offset", profile="chain_" + a.arm)

    offset = tuple(a.goal_offset) if a.arm == "offset" or a.perturb == "offset" else None
    result = run_chain(a.chain, a.checkpoint, a.output, supervisor, goal_offset=offset, label=a.arm,
                       seed_offset=a.seed_offset)
    print(json.dumps(dict(status=result["status"], reason=result["reason"], **result["evaluation"])))


if __name__ == "__main__":
    main()
