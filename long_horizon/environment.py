"""Run one door-task episode in the native simulator, then score it."""
import json
from pathlib import Path
import random
import subprocess
import time
import numpy as np
from .core.contracts import Goal, StepResult
from .core.runtime import run
from .dataset.recorder import EpisodeRecorder, plain
from .evaluation.score import score
from .skills import door_factories
from .skills.clearance import choose_offset, target_free
from .tasks.nav_open_door import TASK

READY_M, READY_RAD = .08, .12
HOME_TOLERANCE = .12
COLLISION_LIMIT = 10


class DoorTruth:
    """Simulator truth. Feeds labels, scoring and the teacher, never a packet."""
    def __init__(self, sim_task, case, home, goal=None, arrival=None):
        self.task, self.case, self.home = sim_task, case, home
        # Set (NavDP without the oracle alignment): arrival(pose) is the active navigation leg's own report.
        self.arrival = arrival
        self.approach = np.asarray(case["approach_pose"], dtype=float)
        self.goal = self.approach if goal is None else np.asarray(goal, dtype=float)
        model = sim_task.env.mj_model
        self.target_bodies = {b for b in range(model.nbody) if self._under_target(model, b)}

    def _under_target(self, model, body):
        while body > 0:
            if (model.body(body).name or "") == self.case["target"]:
                return True
            body = int(model.body_parentid[body])
        return False

    def read(self):
        from navigation_opening.collision_replanning import collision_contacts
        from navigation_opening.native import angle_delta, base_xyyaw
        pose, task = base_xyyaw(self.task), self.task
        near = lambda goal: bool(np.linalg.norm(pose[:2] - goal[:2]) <= READY_M
                                 and abs(angle_delta(goal[2], pose[2])) <= READY_RAD)
        model = task.env.mj_model
        contacts = collision_contacts(model, task.env.mj_datas[0])
        outside = [c for c in contacts if model.body(c["obstacle_body"]).id not in self.target_bodies]
        view = task.env.robots[0].robot_view
        arms = max(float(np.abs(view.get_move_group(a).joint_pos - self.home[a]).max()) for a in ("left_arm", "right_arm"))
        handle = np.asarray(task.get_door_handle_position())
        out = dict(base=pose.tolist(), ready=near(self.approach), at_goal=near(self.goal),
                    approach_distance_m=float(np.linalg.norm(pose[:2] - self.approach[:2])),
                    approach_yaw_error=float(abs(angle_delta(self.approach[2], pose[2]))),
                    handle_distance_m=float(np.linalg.norm(pose[:2] - handle[:2])),
                    handle_bearing_rad=float(angle_delta(np.arctan2(*(handle[1::-1] - pose[1::-1])), pose[2])),
                    success=bool(task.judge_success()), opening_fraction=float(task.get_door_open_percentage()),
                    grasped=bool(task.handle_grasped()), arm_home_error=arms,
                    recovered=bool(arms <= HOME_TOLERANCE and not any(
                        c["obstacle_body"] for c in contacts if model.body(c["obstacle_body"]).id in self.target_bodies)),
                    outside_contacts=sorted({c["obstacle_body"] for c in outside})[:5])
        if self.arrival is not None:
            arrived = bool(self.arrival(pose))
            out.update(arrival_at_goal=arrived, arrival_ready=arrived)
        return out


def run_case(case_path, checkpoint, output, make_supervisor, *, target_description="the door named in the instruction",
             goal_offset=None, label="live", source_root=None, navdp_model_root=None, navdp_align=True,
             handle_locator=None):
    """`make_supervisor(truth_reader)` builds the supervisor; learned ones ignore it."""
    import torch
    from navigation_opening.missions import digest, load, save
    from navigation_opening.native import load_native_task, physics_identity, select_allocated_egl_device
    from navigation_opening.sequences.environment import nonmutating

    case, episode_path = load(case_path)
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if not (checkpoint / "model.pt").is_file():
        raise ValueError("Original MolmoBot checkpoint required")
    root = Path(source_root or Path(__file__).resolve().parents[1])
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
        if sim.config.terminate_upon_success:
            raise ValueError("Native success must not end the episode")
        view = sim.env.robots[0].robot_view
        home = {k: np.asarray(view.get_move_group(k).joint_pos, dtype=float).copy()
                for k in ("left_arm", "right_arm", "torso")}
        approach = np.asarray(case["approach_pose"], dtype=float)
        route = None
        if "navigation_plan" in case:
            route = json.loads((Path(case_path).resolve().parent / case["navigation_plan"]["path"]).read_text())
        goal = applied_offset = None
        if goal_offset is not None:
            # None means no clear wrong parking pose exists: the episode runs unperturbed.
            before = np.asarray(route["pose_waypoints"][-2], dtype=float) if route else None
            goal, applied_offset = choose_offset(approach, goal_offset, target_free(sim, case["target"]), before)
        navigation = None
        if navdp_model_root is not None:
            from navigation_opening.navdp_training.model import load as load_navdp
            navdp, _ = load_navdp(navdp_model_root, "cuda:0")
            navdp.eval()
            # One driver (and head camera) shared by every leg, clean and offset alike.
            navigation = dict(model=navdp, zone=.5, align=navdp_align, cache={})
            if navdp_align == "learned":
                from .alignment.locator import HandleLocator
                navigation["cache"]["locator"] = HandleLocator(handle_locator)
        arrival = None
        if navigation is not None and navdp_align is False:
            def arrival(pose):
                # Inside the current leg's zone (offset or clean goal); heading is free.
                driver = navigation["cache"].get("driver")
                return driver is not None and np.linalg.norm(pose[:2] - driver.approach[:2]) <= navigation["zone"]
        elif navigation is not None and navdp_align in ("handle", "learned"):
            def arrival(pose):
                # At the pose facing the handle that this leg chose on entering its zone.
                from navigation_opening.native import angle_delta
                driver = navigation["cache"].get("driver")
                goal = None if driver is None else driver.zone_target
                return bool(goal is not None and np.linalg.norm(pose[:2] - goal[:2]) <= READY_M
                            and abs(angle_delta(goal[2], pose[2])) <= READY_RAD)
        truth = DoorTruth(sim, case, home, goal, arrival=arrival)
        # The offset applies to the first navigation only; a retry is clean.
        factories = door_factories(sim, case, checkpoint, home, route, navigation=navigation)
        offset_factories = door_factories(sim, case, checkpoint, home, route, approach=goal, navigation=navigation)
        legs = dict(count=0)

        def navigate():
            legs["count"] += 1
            return (offset_factories if goal is not None and legs["count"] == 1 else factories)["navigate"]()

        recorder = EpisodeRecorder(output)
        supervisor = make_supervisor(truth.read)
        receipt = dict(task=TASK.name, label=label, case_path=str(Path(case_path).resolve()), case_sha256=digest(case_path),
                       house=case["house_index"], instruction=case["instruction"], goal_offset=goal_offset,
                       applied_offset=applied_offset,
                       supervisor=supervisor.profile, model_called=supervisor.model_called,
                       privileged_supervisor=bool(supervisor.privileged), device=device, checkpoint=str(checkpoint),
                       navigation=(("NavDP pretrained (head RGB-D and goal pose, no map)"
                                    + {True: "", False: "; no final alignment, stops inside 0.5 m",
                                       "handle": "; inside 0.5 m turns to face the handle from 1.2-1.5 m "
                                                 "(simulator handle position)",
                                       "learned": "; inside 0.5 m turns to face the handle from 1.2-1.5 m "
                                                  f"(handle located from the head camera by {handle_locator})"}[navdp_align])
                                   if navigation else "assisted A* (map and pose)"),
                       arrival=({False: "position within 0.5 m of the navigation goal, heading free",
                                 "handle": "pose within 8 cm and 0.12 rad of the handle-facing pose",
                                 "learned": "pose within 8 cm and 0.12 rad of the estimated handle-facing pose"}[navdp_align]
                                if truth.arrival is not None else "pose within 8 cm and 0.12 rad"),
                       navdp_model_root=str(navdp_model_root) if navigation else None,
                       opening="pretrained MolmoBot, simulator-derived point",
                       source_sha256={str(p.relative_to(Path(__file__).parent)): digest(p)
                                      for p in sorted(Path(__file__).parent.rglob("*.py"))})
        save(output / "receipt.json", plain(receipt))
        counter = dict(actions=0, blocked=0, ever=False)

        def record(skill):
            value = truth.read()
            counter["ever"] |= value["success"]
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
        result = run(TASK, Goal(case["instruction"], target_description), observation, supervisor,
                     dict(factories, navigate=navigate), advance,
                     guard=lambda callback: nonmutating(sim, callback),
                     # Handle contact is the task; only sustained navigation contact elsewhere aborts.
                     safety_abort=lambda skill: counter["blocked"] >= COLLISION_LIMIT,
                     on_query=recorder.query, event_sink=recorder.event)
        result["evaluation"] = score(result, bool(sim.judge_success()), float(sim.get_door_open_percentage()),
                                     ever_success=counter["ever"])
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
