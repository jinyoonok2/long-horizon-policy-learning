"""Navigation-only rollouts from a door-task start: assisted A* or NavDP (pretrained or fine-tuned).

Success means reaching the opening pose (`ready`: 8 cm, 0.12 rad). NavDP drives until it is within
--zone metres of the reference goal; a straight final alignment then completes the approach, and
both moments are recorded. NavDP sees only a head RGB-D camera matched to its training renders
(fov 138.3 degrees, square, 224 px) and the recorded reference goal in its own frame; the goal is
not perception-derived. Collision contacts are recorded; sustained contact aborts as in the task runtime.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import random
import time
import numpy as np

# Head camera used to render NavDP's training features (LRL recordings, frozen config).
TRAINING_CAMERA = dict(reference_body_names=["robot_0/link_head_2"],
                       camera_offset=[0.05116363614797592, -0.008434005081653595, 0.04281100258231163],
                       lookat_offset=[0.0, 0.0, 0.07999999821186066],
                       camera_quaternion=[0.5019029378890991, 0.49527445435523987, -0.5216531753540039, -0.4802859425544739],
                       camera_fov=138.34353348413956)
STRIDE, MEMORY, SIZE = 5, 8, 224
COLLISION_LIMIT = 10


def square(frame, size, interpolation):
    import cv2
    h, w = frame.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    # Same focal length on both axes: the centred square has the trained horizontal and vertical fov.
    return cv2.resize(frame[top:top + side, left:left + side], (size, size), interpolation=interpolation)


# MolmoBot's door data places the base 1.0-1.5 m from the door's leaf body, facing it (+-0.25 rad). Our 50
# recorded approach poses lie 1.00-1.51 m from the handle (10th percentile 1.19, median 1.42) and face it to
# within 15 degrees (handle located by trilateration from recorded handle distances).
HANDLE_RANGE = (1.2, 1.5)


def facing_pose(current, handle, distance=HANDLE_RANGE):
    """Base pose on the line from the handle through the robot, clipped into `distance`, facing the handle."""
    handle = np.asarray(handle, float)[:2]
    away = np.asarray(current[:2], float) - handle
    length = float(np.linalg.norm(away))
    if length < 1e-6:
        raise ValueError("Robot is at the handle position")
    xy = handle + away / length * float(np.clip(length, *distance))
    to = handle - xy
    return np.r_[xy, np.arctan2(to[1], to[0])]


class NavDPDriver:
    def __init__(self, sim, model, approach, zone):
        from molmo_spaces.env.camera_manager import RobotMountedCamera
        self.sim, self.model, self.approach, self.zone = sim, model, np.asarray(approach, float), zone
        registry = sim.env.camera_manager.registry
        registry.add_camera(RobotMountedCamera("navdp_head", up_axis="z", **TRAINING_CAMERA))
        self.memory = deque(maxlen=MEMORY)
        self.target, self.steps, self.zone_action, self.calls = None, 0, None, 0
        # Inside the zone: True drives straight to the oracle approach pose, False holds still, "handle" turns to
        # face the door handle from HANDLE_RANGE metres (the placement rule of MolmoBot's door data generation)
        # using the simulator's handle position, "learned" does the same with the handle located by `locator`.
        self.align, self.zone_target, self.locator = True, None, None
        self.in_zone, self.zone_entry, self.handle_estimates, self.search = False, None, [], 0
        self.alignment_log = []

    def reset_zone(self):
        self.in_zone, self.zone_target, self.zone_entry, self.handle_estimates, self.search = False, None, None, [], 0
        self.alignment_log = []

    def learned_target(self, current):
        """Locate the handle from the head camera, average estimates in the world frame, face it from the entry line."""
        if self.zone_entry is None:
            self.zone_entry = current.copy()
        if self.zone_target is None or self.steps % STRIDE == 0:
            rgb, depth = self.raw()
            xy, p = self.locator(rgb, depth)
            c, s = np.cos(current[2]), np.sin(current[2])
            world = current[:2] + np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])
            self.alignment_log.append(dict(action=self.steps, base=current.tolist(), handle=world.tolist(), p=p))
            if p >= .5:
                self.handle_estimates.append(world)
            if self.handle_estimates:
                self.zone_target = facing_pose(self.zone_entry, np.mean(self.handle_estimates, axis=0))
        self.steps += 1
        if self.zone_target is not None:
            return self.zone_target
        # Handle not in view yet: turn in place (at most one full turn, then hold).
        self.search += 1
        return current + np.array([0., 0., .1]) if self.search <= 63 else current

    def raw(self):
        """Square head RGB (uint8) and depth in metres (0 where invalid), as NavDP and the handle locator see them."""
        import cv2
        env = self.sim.env
        env.camera_manager.registry.update_all_cameras(env)
        rgb = np.asarray(env.render_rgb_frame("navdp_head"))
        depth = np.asarray(env.render_depth_frame("navdp_head"), dtype=np.float32)
        rgb = square(rgb, SIZE, cv2.INTER_AREA)
        depth = square(depth, SIZE, cv2.INTER_NEAREST).copy()
        depth[(depth < .1) | (depth > 5) | ~np.isfinite(depth)] = 0
        return rgb, depth

    def frame(self):
        rgb, depth = self.raw()
        image = np.ascontiguousarray(rgb[..., ::-1]).astype(np.float32) / 255.  # BGR/255, as trained
        return image, depth[..., None]

    def action(self, actions):
        from navigation_opening.native import base_xyyaw, relative_base_action
        current = base_xyyaw(self.sim)
        # Once inside the zone the leg stays in its final alignment, even if the handle-facing pose lies outside.
        if self.in_zone or np.linalg.norm(current[:2] - self.approach[:2]) <= self.zone:
            if not self.in_zone:
                self.in_zone, self.zone_action = True, actions
            if self.align == "handle":
                if self.zone_target is None:
                    self.zone_target = facing_pose(current, np.asarray(self.sim.get_door_handle_position(), float))
                return relative_base_action(current, self.zone_target)
            if self.align == "learned":
                return relative_base_action(current, self.learned_target(current))
            return relative_base_action(current, self.approach if self.align else current)
        if self.steps % STRIDE == 0:
            image, depth = self.frame()
            self.memory.append(image)
            history = [np.zeros((SIZE, SIZE, 3), np.float32)] * (MEMORY - len(self.memory)) + list(self.memory)
            c, s = np.cos(current[2]), np.sin(current[2])
            d = self.approach[:2] - current[:2]
            goal = np.array([[c * d[0] + s * d[1], -s * d[0] + c * d[1], 0.]], dtype=np.float32)
            goal = np.clip(goal, [0., -10., -10.], [10., 10., 10.])
            _, _, best, _ = self.model.predict_pointgoal_action(goal, np.array([history]), np.array([depth]))
            self.calls += 1
            local = best[0, 0, 0]  # first waypoint (0.5 s ahead) of the critic's preferred trajectory
            world = current[:2] + np.array([c * local[0] - s * local[1], s * local[0] + c * local[1]])
            self.target = np.r_[world, current[2] + local[2]]
        self.steps += 1
        return relative_base_action(current, self.target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=("astar", "navdp"), required=True)
    p.add_argument("--model-root", type=Path, help="pinned NavDP download")
    p.add_argument("--weights", type=Path, help="fine-tuned NavDP state dict; omit for the pretrained model")
    p.add_argument("--budget", type=int, default=1000)
    p.add_argument("--zone", type=float, default=.5)
    a = p.parse_args()
    import torch
    from navigation_opening.missions import load, save
    from navigation_opening.native import base_xyyaw, load_native_task, select_allocated_egl_device
    from ..environment import DoorTruth
    from ..skills.navigate import AStarNavigation
    case, episode_path = load(a.case)
    for seeder in (random.seed, np.random.seed, torch.manual_seed):
        seeder(case["seed"])
    device = select_allocated_egl_device()
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "status.json", dict(state="loading"))
    sampler = None
    try:
        sampler, sim, observation = load_native_task(case, episode_path, a.output / "native", a.budget + 1)
        view = sim.env.robots[0].robot_view
        home = {k: np.asarray(view.get_move_group(k).joint_pos, float).copy() for k in ("left_arm", "right_arm", "torso")}
        truth = DoorTruth(sim, case, home)
        approach = np.asarray(case["approach_pose"], float)
        if a.method == "astar":
            route = None
            if "navigation_plan" in case:
                route = json.loads((a.case.resolve().parent / case["navigation_plan"]["path"]).read_text())
            driver = AStarNavigation(sim, case["target"], approach, route, cache={})
            driver.activate(observation)
            act = lambda n: driver.action(observation)
            model_name = "assisted A* (oracle map and pose)"
        else:
            from navigation_opening.navdp_training.model import load as load_navdp
            model, _ = load_navdp(a.model_root, "cuda:0")
            if a.weights:
                model.load_state_dict(torch.load(a.weights, map_location="cuda:0", weights_only=True), strict=True)
            model.eval()
            driver = NavDPDriver(sim, model, approach, a.zone)
            act = driver.action
            model_name = "NavDP fine-tuned" if a.weights else "NavDP pretrained"
        save(a.output / "status.json", dict(state="running"))
        poses, contacts, blocked, outcome, start = [], 0, 0, "budget_exhausted", base_xyyaw(sim)
        began = time.perf_counter()
        for n in range(a.budget):
            state = truth.read()
            poses.append(state["base"])
            if state["ready"]:
                outcome = "reached_opening_pose"
                break
            action = act(n)
            sim.step(action)
            touching = bool(truth.read()["outside_contacts"])
            contacts += touching
            blocked = blocked + 1 if touching else 0
            if blocked >= COLLISION_LIMIT:
                outcome = "collision_abort"
                break
        final = truth.read()
        path = np.asarray(poses)
        result = dict(method=model_name, case=str(a.case), house=case["house_index"], device=device, outcome=outcome,
                      reached=outcome == "reached_opening_pose", actions=len(poses) - 1,
                      straight_line_m=float(np.linalg.norm(approach[:2] - start[:2])),
                      path_length_m=float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()) if len(path) > 1 else 0.,
                      final_distance_m=final["approach_distance_m"], final_yaw_error=final["approach_yaw_error"],
                      min_distance_m=float(min(np.linalg.norm(np.asarray(poses)[:, :2] - approach[:2], axis=1))),
                      contact_steps=int(contacts),
                      zone_m=a.zone if a.method == "navdp" else None,
                      zone_reached_action=getattr(driver, "zone_action", None),
                      policy_calls=getattr(driver, "calls", None), weights=str(a.weights) if a.weights else None,
                      goal="recorded reference opening pose (not perception-derived)",
                      seconds=time.perf_counter() - began)
        np.save(a.output / "path.npy", path)
        save(a.output / "result.json", result)
        save(a.output / "status.json", dict(state="complete", outcome=outcome))
        print(json.dumps(result))
    except BaseException as error:
        save(a.output / "status.json", dict(state="technical_error", error_type=type(error).__name__, error=str(error)[:500]))
        raise
    finally:
        if sampler is not None:
            sampler.close()


if __name__ == "__main__":
    main()
