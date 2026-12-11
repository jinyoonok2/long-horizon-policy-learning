"""Chain expert: LRL's navigate -> open door, then retract -> navigate -> approach -> pick.

The door part is LRL's ``NavThenDoorOpeningPolicy`` unchanged. After it finishes, the
door is checked (openness threshold of the door task); then the arms return to the
initial pose, the base crosses the doorway straight along its normal (A* to a point in
front of it, then straight through), A* drives to the pick approach pose chosen by the sampler,
a short straight approach removes the planner's grid error, and MolmoSpaces' cuRobo pick
expert (the one behind MolmoBot's pick data) runs from there.

Phase ids written per step (policy_phase): top-level stages 0-10 (pass_door = 8, park_error = 9,
recover = 10), door sub-phases 100 + DoorOpeningPhase, pick sub-phases 200 + PickAndPlacePhase index.

With policy.retry_stages a failed door or pick attempt does not end the chain: the robot lets go, homes
the arms, backs off ("recover") and the expert tries again from a shifted pose (chain.attempts).
"""
from collections import Counter
from dataclasses import dataclass
from enum import Enum
import gc
import itertools
import logging
import types
from typing import Any

import mujoco
import numpy as np

from lrl_molmospaces_extensions.policy.nav_then_door_opening_policy import (
    NavThenDoorOpeningPhase,
    NavThenDoorOpeningPolicy,
)
from lrl_molmospaces_extensions.policy.navigation.door_navigation_policy import (
    NavDoorAStarSmoothPlannerPolicy,
)

log = logging.getLogger(__name__)

ARM_HOME = np.array([0.5, 0.0, 0.0, -2.3, 0.0, -0.5, 0.0])  # RBY1 init arm pose (MolmoSpaces RBY1Config)
# pick_result entries of one pick attempt: on a retry they move into chain.attempts, the next attempt starts empty.
PICK_ATTEMPT_KEYS = ("navigation_succeeded", "navigation_end_distance_m", "gpu_free_gb_before_pick",
                     "gpu_free_gb_at_error", "error_type", "error_message", "plan_batches", "pregrasp_offsets",
                     "grasp_from_plan", "straight_grasp", "grasp_line_back_to_pregrasp", "vertical_lift",
                     "grasp_trace", "grasp_trace_error", "gripper_filled", "hold", "lifted_instant", "lifted", "arm",
                     "lift_state", "lift_state_error")


def static_collision_geoms(model) -> np.ndarray:
    """Collidable non-plane geoms that no joint or mocap moves (furniture, walls, door frames)."""
    moving = np.zeros(model.nbody, dtype=bool)
    for body in range(1, model.nbody):  # MuJoCo lists parents before children
        moving[body] = (model.body_jntnum[body] > 0 or model.body_mocapid[body] >= 0
                        or moving[model.body_parentid[body]] or model.body(body).name.startswith("robot_"))
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    return np.where(collidable & ~plane & ~moving[model.geom_bodyid])[0]


def box_overlaps_base(pose7, dims, margin: float = 0.0) -> bool:
    """Cuboid (pose [x y z qw qx qy qz] and dims in the base frame) intersects the RB-Y1 base box."""
    from scipy.spatial.transform import Rotation

    pose7 = np.asarray(pose7, dtype=float)
    rotation = Rotation.from_quat(pose7[3:], scalar_first=True).as_matrix()
    return oriented_box_overlaps_base(pose7[:3], rotation, dims, margin)


def oriented_box_overlaps_base(center, rotation, dims, margin: float = 0.0) -> bool:
    """Box (centre, rotation, full dims; base frame) intersects the base box grown by ``margin``.

    Separating axes in x-y (the base's two axes and the box's two horizontal axes) plus a z interval
    test; the box is assumed upright (rotation about z only). Earlier the box's corners were taken to
    the base frame and their axis-aligned bounds compared, which for a long wall at a slanted base yaw
    spans the whole base: walls within 1 m were dropped as "overlapping" (start in collision).
    """
    from chain_data.config import BASE_BOX_HI, BASE_BOX_LO

    lo, hi = np.asarray(BASE_BOX_LO, dtype=float) - margin, np.asarray(BASE_BOX_HI, dtype=float) + margin
    center, rotation, half = np.asarray(center, dtype=float), np.asarray(rotation, dtype=float), np.asarray(dims, dtype=float) / 2
    z_half = float(np.abs(rotation[2]) @ half)
    if center[2] + z_half <= lo[2] or center[2] - z_half >= hi[2]:
        return False
    base_center, base_half = (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2
    axes_box = rotation[:2, :2].T  # rows: the box's x and y axes in the base x-y plane
    offset = center[:2] - base_center
    for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), *axes_box):
        norm = np.linalg.norm(axis)
        if norm < 1e-9:
            continue
        axis = axis / norm
        box_radius = abs(axis @ rotation[:2, 0]) * half[0] + abs(axis @ rotation[:2, 1]) * half[1]
        base_radius = abs(axis[0]) * base_half[0] + abs(axis[1]) * base_half[1]
        if abs(axis @ offset) >= box_radius + base_radius:
            return False
    return True


class GraspLineBlocked(ValueError):
    """No GRASP line without driving the base into static geometry (the expert returns to PREGRASP)."""


def arm_line_ik(model, data, site_id, joint_ids, limits, target, step_m, damping=0.05, iterations=60,
                pos_tol=0.004, rot_tol=0.02, final_pos_tol=0.002, max_step_rad=0.2, base_joint_ids=None,
                base_weight=0.1, base_ok=None):
    """Joints that move ``site_id`` along a straight line to ``target`` (4x4 world); torso fixed.

    Damped least squares on a scratch MjData, one solve every ``step_m`` (orientation slerped), each seeded
    by the last, so the path is continuous and stays on the line. cuRobo's GRASP IK (upstream and the
    earlier line version) solves the 3 base joints without collision checks and returns the best of
    many seeds: u house 15 moved the base 0.28 m into two walls, and line segments jumped 1.2-1.7 rad.
    ``base_joint_ids``: the holonomic base joints (world x, y, yaw) join with weight ``base_weight`` (they
    move only where the arm alone falls short), and every waypoint's base must pass ``base_ok``.
    Returns (list of joint arrays: arm, then base if used; info); the list is None on failure.
    """
    from scipy.spatial.transform import Rotation, Slerp

    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    ids = list(joint_ids) + (list(base_joint_ids) if base_joint_ids is not None else [])
    n_arm = len(joint_ids)
    qadr, dadr = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    limits = np.asarray(limits, dtype=float)
    lo = np.r_[limits[:, 0], np.full(len(ids) - n_arm, -np.inf)]
    hi = np.r_[limits[:, 1], np.full(len(ids) - n_arm, np.inf)]
    weight = np.r_[np.ones(n_arm), np.full(len(ids) - n_arm, float(base_weight))]

    def site_pose():
        mujoco.mj_kinematics(model, scratch)
        return scratch.site_xpos[site_id].copy(), scratch.site_xmat[site_id].reshape(3, 3).copy()

    start_p, start_r = site_pose()
    target = np.asarray(target, dtype=float)
    distance = float(np.linalg.norm(target[:3, 3] - start_p))
    count = max(1, int(np.ceil(distance / float(step_m))))
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([start_r, target[:3, :3]])))
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    q = scratch.qpos[qadr].copy()
    path, info = [], dict(segments=count, distance_m=round(distance, 4), base=base_joint_ids is not None)
    for k in range(1, count + 1):
        goal_p = start_p + (target[:3, 3] - start_p) * k / count
        goal_r = slerp([k / count]).as_matrix()[0]
        tol = final_pos_tol if k == count else pos_tol
        for _ in range(iterations):
            p, r = site_pose()
            error = np.concatenate([goal_p - p, Rotation.from_matrix(goal_r @ r.T).as_rotvec()])
            if np.linalg.norm(error[:3]) < tol and np.linalg.norm(error[3:]) < rot_tol:
                break
            mujoco.mj_comPos(model, scratch)
            mujoco.mj_jacSite(model, scratch, jacp, jacr, site_id)
            jac = np.vstack([jacp[:, dadr], jacr[:, dadr]])
            dq = weight * (jac.T @ np.linalg.solve((jac * weight) @ jac.T + damping ** 2 * np.eye(6), error))
            dq *= min(1.0, max_step_rad / max(1e-9, float(np.max(np.abs(dq)))))
            q = np.clip(q + dq, lo, hi)
            scratch.qpos[qadr] = q
        else:
            p, r = site_pose()
            info.update(failed_segment=k, pos_error=round(float(np.linalg.norm(goal_p - p)), 4),
                        rot_error=round(float(np.linalg.norm(Rotation.from_matrix(goal_r @ r.T).as_rotvec())), 4))
            return None, info
        if base_ok is not None and len(ids) > n_arm and not base_ok(q[n_arm:]):
            info.update(failed_segment=k, base_collision=np.round(q[n_arm:], 3).tolist())
            return None, info
        path.append(q.copy())
    if len(ids) > n_arm:
        info["base_shift_m"] = round(float(np.linalg.norm(path[-1][n_arm:n_arm + 2] - data.qpos[qadr][n_arm:n_arm + 2])), 4)
    return path, info


def static_clearance(model, data, geoms, xy, z0, top, min_height, search: float = 1.0) -> float:
    """Distance (x, y) from ``xy`` to the nearest static geometry at base height, capped at ``search``."""
    from molmo_spaces.utils.mj_model_and_data_utils import geom_aabb

    xy = np.asarray(xy, dtype=float)[:2]
    near = geoms[np.linalg.norm(data.geom_xpos[geoms, :2] - xy, axis=1) <= search + model.geom_rbound[geoms]]
    best = float(search)
    for geom in near:
        center, size = geom_aabb(model, data, [int(geom)])
        lo, hi = center - size / 2, center + size / 2
        if min(hi[2], z0 + top) - max(lo[2], z0) < 0.01 or hi[2] < z0 + min_height:
            continue
        best = min(best, float(np.linalg.norm(np.maximum(0.0, np.maximum(lo[:2] - xy, xy - hi[:2])))))
    return best


def turn_point_offset(model, data, geoms, approach, z0, offsets, policy_config) -> tuple[float | None, float]:
    """First pre-approach offset whose point leaves room to turn the base in place, and its clearance.

    The base turns in place at the pre-approach point; its corners sweep a 0.47 m circle. v11 house 1:
    a 2 rad turn at a point 0.35 m behind an approach pose in a room corner drove the base 0.16 m into
    two walls.
    """
    heading = np.array([np.cos(approach[2]), np.sin(approach[2])])
    best = 0.0
    for offset in offsets:
        point = np.asarray(approach[:2], dtype=float) - offset * heading
        clearance = static_clearance(model, data, geoms, point, z0, policy_config.base_obstacle_top_m,
                                     policy_config.base_obstacle_min_height_m)
        best = max(best, clearance)
        if clearance >= policy_config.turn_clearance_m:
            return float(offset), clearance
    return None, best


def doorway_gap(model, data, center, normal, half_depth, z0, z_lo=0.03, z_hi=1.6, search=1.2):
    """Free stretch across a doorway along the whole crossing path, from every collidable geom.

    Pilot v11 houses 3 and 6: the base drove straight along the centre of the doorway's static geoms
    (1.9-2.0 m wide, frame included) and hit the opened leaf and its handle, which stand in the
    opening next to the hinge. Here every collidable non-robot geom (walls, frame, leaf, handle,
    furniture) whose world AABB reaches into the band |n| <= half_depth around the doorway and
    z0+z_lo..z0+z_hi blocks its interval along the tangent t = (-n_y, n_x). Returns the free
    interval (t_lo, t_hi) relative to ``center`` that overlaps |t| <= 0.5 most (widest on ties), or None.
    """
    from molmo_spaces.utils.mj_model_and_data_utils import geom_aabb

    center, normal = np.asarray(center, dtype=float)[:2], np.asarray(normal, dtype=float)[:2]
    tangent = np.array([-normal[1], normal[0]])
    robot = np.array([model.body(int(model.body_rootid[b])).name.startswith("robot_") for b in range(model.nbody)])
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    reach = np.hypot(search, half_depth)
    near = np.where(collidable & ~plane & ~robot[model.geom_bodyid]
                    & (np.linalg.norm(data.geom_xpos[:, :2] - center, axis=1) <= reach + model.geom_rbound))[0]
    blocked = [(-np.inf, -search), (search, np.inf)]
    for geom in near:
        middle, size = geom_aabb(model, data, [int(geom)])
        lo, hi = middle - size / 2, middle + size / 2
        if hi[2] < z0 + z_lo or lo[2] > z0 + z_hi:
            continue
        corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]) - center
        along_n, along_t = corners @ normal, corners @ tangent
        if along_n.max() < -half_depth or along_n.min() > half_depth:
            continue
        blocked.append((float(along_t.min()), float(along_t.max())))
    blocked.sort()
    gaps, reach_t = [], blocked[0][1]
    for lo, hi in blocked[1:]:
        if lo > reach_t:
            gaps.append((reach_t, lo))
        reach_t = max(reach_t, hi)
    if not gaps:
        return None
    return max(gaps, key=lambda g: (max(0.0, min(g[1], 0.5) - max(g[0], -0.5)), g[1] - g[0]))


def door_leaf_boxes(model, data, door_body: int) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Leaf of a door as oriented boxes: (body, centre, rotation, full dims) in the world, one per body.

    Bodies: the door body and its descendants that have children; childless descendants are its
    handles (MolmoSpaces' Door._get_handle_leaf_body_ids) and stay out, so the gripper can reach
    them. Each box bounds that body's collidable geoms (their local AABB corners) in the body frame.
    """
    children: dict[int, list[int]] = {}
    for body in range(1, model.nbody):
        children.setdefault(int(model.body_parentid[body]), []).append(body)
    bodies, stack = [], [door_body]
    while stack:
        body = stack.pop()
        if body == door_body or children.get(body):
            bodies.append(body)
        stack.extend(children.get(body, []))
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    boxes = []
    for body in bodies:
        geoms = [g for g in np.flatnonzero(model.geom_bodyid == body)
                 if model.geom_contype[g] or model.geom_conaffinity[g]]
        if not geoms:
            continue
        rotation, origin = data.xmat[body].reshape(3, 3), data.xpos[body]
        points = []
        for geom in geoms:
            centre, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
            corners = data.geom_xpos[geom] + (centre + signs * half) @ data.geom_xmat[geom].reshape(3, 3).T
            points.append((corners - origin) @ rotation)
        points = np.concatenate(points)
        lo, hi = points.min(0), points.max(0)
        boxes.append((int(body), origin + rotation @ ((lo + hi) / 2), rotation.copy(), hi - lo))
    return boxes


def base_slab_cuboids(model, data, base_tf, geoms, radius, top, min_height, max_count, in_robot_frame=True,
                      margin: float = 0.0, from_floor: bool = False, inflate: float = 0.0):
    """Static geometry next to the robot as cuRobo cuboids from the floor to ``top`` above the base.

    The door expert's cuRobo world has walls (one geom per wall body survives its name-keyed dict),
    other doors and nearby objects but not the frame of the door it opens; the pick expert's has the
    target, its support, objects on it and walls. Neither has all furniture next to the base, so
    both planned the base into doorways, walls and drawers (pilot v7). Each geom's world AABB is
    clipped to base height (arms and torso are higher, so their planning is unchanged); slabs that
    already overlap the base box are dropped (the start would be in collision) and counted.
    ``from_floor``: each slab reaches down to the floor. A geom that starts above the floor but below
    the base top still blocks the base box; clipped, a bed's 0.3-0.6 m mattress became a 0.3-0.45 m
    slab that the stock base spheres (z 0.02-0.18) pass under (pick-only q house 22: base and lower
    torso pushed into the bed on every plan).
    Returns (cuboid dicts, stats).
    """
    from molmo_spaces.utils.mj_model_and_data_utils import geom_aabb
    from molmo_spaces.utils.pose import pose_mat_to_7d

    base_tf = np.asarray(base_tf, dtype=float)
    xy, z0 = base_tf[:2, 3], float(base_tf[2, 3])
    world_to_base = np.linalg.inv(base_tf)
    near = geoms[np.linalg.norm(data.geom_xpos[geoms, :2] - xy, axis=1) <= radius + model.geom_rbound[geoms]]
    kept, dropped, inflated = [], [], []
    for geom in near:
        center, size = geom_aabb(model, data, [int(geom)])
        lo, hi = center - size / 2, center + size / 2
        if from_floor and lo[2] > z0 + top:
            continue
        lo[2], hi[2] = (z0 if from_floor else max(lo[2], z0)), min(hi[2], z0 + top)
        if hi[2] - lo[2] < 0.01 or hi[2] < z0 + min_height:
            continue
        gap = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo[:2] - xy, xy - hi[:2]))))
        if gap > radius:
            continue
        box_tf = np.eye(4)
        box_tf[:3, 3] = (lo + hi) / 2
        box_tf = world_to_base @ box_tf
        if oriented_box_overlaps_base(box_tf[:3, 3], box_tf[:3, :3], hi - lo, margin):
            dropped.append(model.body(int(model.body_rootid[model.geom_bodyid[geom]])).name)
            continue
        for grow in (inflate, inflate / 2) if inflate > 0 else ():
            # x-y growth for the sphere model's gaps at the base box corners (grown spheres: 5 cm at
            # z 0.14, 8-9 cm at z 0.03 and 0.26); less, then none, where it would reach the base now.
            grown = np.r_[grow, grow, 0.0]
            if not oriented_box_overlaps_base(box_tf[:3, 3], box_tf[:3, :3], hi - lo + 2 * grown, 0.01):
                lo, hi = lo - grown, hi + grown
                inflated.append(grow)
                break
        kept.append((gap, int(geom), lo, hi))
    kept.sort(key=lambda k: k[0])
    cuboids = []
    for gap, geom, lo, hi in kept[:max_count]:
        pose = np.eye(4)
        pose[:3, 3] = (lo + hi) / 2
        if in_robot_frame:
            pose = world_to_base @ pose
        cuboids.append(dict(name=f"chain_base_slab_{geom}", pose=pose_mat_to_7d(pose).tolist(),
                            dims=(hi - lo).tolist()))
    stats = dict(slabs=len(cuboids), candidates=len(kept), dropped_overlap=len(dropped),
                 dropped_bodies=sorted(set(dropped))[:6])
    if inflate > 0:
        stats.update(inflated_full=sum(g == inflate for g in inflated), inflated_half=sum(g < inflate for g in inflated))
    return cuboids, stats


class ChainStage(str, Enum):
    NAVIGATE_DOOR = "navigate_door"
    FINAL_ALIGN = "final_align"
    DOOR_OPENING = "door_opening"
    RETRACT = "retract"
    NAVIGATE_OBJECT = "navigate_object"
    APPROACH = "approach"
    PICK = "pick"
    DONE = "done"
    PASS_DOOR = "pass_door"  # added after the others so earlier stage ids stay the same
    PARK_ERROR = "park_error"  # perturbed chains: driving to / holding at a wrong parking pose (not to imitate)
    RECOVER = "recover"  # after a failed attempt (policy.retry_stages): let go, home the arms, back off


STAGE_IDS = {stage.value: i for i, stage in enumerate(ChainStage)}
# Expert phase names, copied so this module imports without cuRobo (which needs a GPU at import);
# checked against the experts' own enums when they are created (check_phase_names).
DOOR_PHASES = {"navigate_to_door": 0, "reach_pre_grasp": 1, "reach_grasp": 2, "grasp_handle": 3,
               "open_door": 4, "release_handle": 5, "complete": 6, "recovery": 7}  # opening_solver.DoorOpeningPhase
PICK_PHASES = {"pregrasp": 0, "grasp": 1, "lift": 2, "place": 3, "postplace": 4, "done": 5}  # PickAndPlacePhase


def all_phase_ids() -> dict[str, int]:
    phases = dict(STAGE_IDS)
    phases["door_opening:delegate"] = STAGE_IDS["door_opening"]
    phases["pick:delegate"] = STAGE_IDS["pick"]
    phases.update({f"door_opening:{name}": 100 + value for name, value in DOOR_PHASES.items()})
    phases.update({f"pick:{name}": 200 + value for name, value in PICK_PHASES.items()})
    return phases


def check_phase_names(expert_phases: dict, expected: dict, label: str) -> None:
    actual = {str(name).lower(): int(value) for name, value in expert_phases.items()}
    if actual != expected:
        raise RuntimeError(f"{label} expert phases changed: {actual} != {expected}")


@dataclass
class PickNavTarget:
    """Navigation target with a position (the A* policy faces it at the end)."""

    name: str
    position: np.ndarray


class ChainNavPolicy(NavDoorAStarSmoothPlannerPolicy):
    """LRL's A* door navigation; with ``goal_override`` set it drives to that exact goal position."""

    goal_override: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def target_pos_quat(self):
        if self.goal_override is not None:
            return self.goal_override
        return super().target_pos_quat

    def stop_plan(self, waypoints: np.ndarray) -> np.ndarray:
        if self.goal_override is not None:
            return waypoints
        return super().stop_plan(waypoints)

    # Set by ChainPolicy (policy.nav_turn_guard): xy -> static clearance (m); turns need turn_clearance_m.
    turn_clearance = None
    turn_clearance_m: float = 0.5
    turn_guard_log: list | None = None
    turn_guard_start_only: bool = False  # policy.nav_turn_guard_start_only

    def build_policy_plan(self, world_waypoints):
        try:
            plan = super().build_policy_plan(world_waypoints)
        except (TypeError, ValueError) as exc:
            # LRL fits a cubic spline (splprep), which needs more than 3 path points: a goal 0.2 m away (retry
            # check, house 1185) gave a 2-3 point A* path and "m > k must hold". Short paths go straight instead.
            log.warning("[CHAIN] spline plan failed (%s); straight plan to the goal", exc)
            plan = self._straight_plan(world_waypoints)
            if self.turn_guard_log is not None and len(self.turn_guard_log) < 20:
                self.turn_guard_log.append(dict(straight_plan=f"{type(exc).__name__}: {exc}"[:100], rows=len(plan)))
        if self.turn_clearance is None or len(plan) < 2:
            return plan
        try:
            return self._guard_turns(np.asarray(plan, dtype=float))
        except Exception as exc:  # keep LRL's plan; recorded
            log.exception("[CHAIN] nav turn guard failed")
            if self.turn_guard_log is not None and len(self.turn_guard_log) < 20:
                self.turn_guard_log.append(dict(error=f"{type(exc).__name__}: {exc}"[:200]))
            return plan

    def _straight_plan(self, world_waypoints) -> np.ndarray:
        """Rows (x, y, yaw) straight to the path's end with the heading held (holonomic base), at most
        path_max_inter_waypoint_dist apart, then LRL's final turn to face the target."""
        points = np.asarray(self.stop_plan(world_waypoints), dtype=float).reshape(-1, 2)
        start = np.asarray(self.robot_view.base.pose[:2, 3], dtype=float)
        goal = points[-1]
        yaw = float(np.asarray(self.robot_view.get_noop_ctrl_dict(["base"])["base"][2]).reshape(-1)[0])
        count = max(1, int(np.ceil(np.linalg.norm(goal - start) / self.config.policy_config.path_max_inter_waypoint_dist)))
        rows = [[*(start + (goal - start) * i / count), yaw] for i in range(1, count + 1)]
        target = np.asarray(self.target_object.position, dtype=float)[:2]
        final = float(np.arctan2(target[1] - goal[1], target[0] - goal[0]))
        for theta in self.max_angle_waypoints(np.stack([yaw, final])[:, None]):
            rows.append([goal[0], goal[1], float(np.asarray(theta).reshape(-1)[0])])
        return np.array(rows, dtype=float)

    def _guard_turns(self, plan: np.ndarray) -> np.ndarray:
        """LRL's plan with the heading held wherever the base has no room to turn (holonomic base).

        LRL turns in place at the start to the path tangent, follows the tangent and turns in place at the
        goal; A* keeps the centre 0.35 m from walls but the base corners sweep a 0.47 m circle. Chain l:
        two of three door navigations failed in the first turn at the start (base shoved 0.2-0.46 m, then
        stuck against two walls). Here the heading changes only at points with static clearance >=
        turn_clearance_m; elsewhere the base translates with the heading it has. At the last such point
        it turns to the goal heading, so the final in-place turn is small.

        turn_guard_start_only: the heading is held only up to the first point with clearance; the base turns
        there to LRL's heading and LRL's rows follow unchanged. Chains m/n/o h1 t1: the full guard held a
        heading 0.6 rad off the tangent into a narrow diagonal passage and the base stuck between two walls
        (LRL's tangent heading passed in l).
        """
        xy = plan[:, :2]
        final_xy, final_theta = xy[-1], float(plan[-1, 2])
        end = len(plan)
        while end > 0 and np.linalg.norm(xy[end - 1] - final_xy) < 1e-6:
            end -= 1  # rows from ``end`` on: LRL's final turn at the goal
        clear = np.array([self.turn_clearance(p) >= self.turn_clearance_m for p in xy[:end]], dtype=bool)
        yaw = float(np.asarray(self.robot_view.get_noop_ctrl_dict(["base"])["base"][2]).reshape(-1)[0])

        def turn(x, y, start, target):
            return [[x, y, float(np.asarray(a).reshape(-1)[0])]
                    for a in self.max_angle_waypoints(np.array([[start], [target]]))]

        rows, held, turns, handed = [], 0, 0, None
        for i in range(end):
            x, y, theta = plan[i]
            if clear[i]:
                start_only = self.turn_guard_start_only
                desired = float(theta) if start_only or clear[i + 1:].any() else final_theta
                if abs(np.arctan2(np.sin(desired - yaw), np.cos(desired - yaw))) > 1e-3:
                    rows += turn(x, y, yaw, desired)
                    turns += 1
                    yaw = desired
                if start_only:  # LRL's rows from here on (tangent heading, final turn at the goal)
                    rows += [[float(v) for v in r] for r in plan[i:]]
                    handed, yaw = i, final_theta
                    break
            else:
                held += 1
            rows.append([x, y, yaw])
        if handed is None:
            rows += turn(final_xy[0], final_xy[1], yaw, final_theta)
        out = [rows[0]]
        for row in rows[1:]:
            if np.max(np.abs(np.asarray(row) - np.asarray(out[-1]))) > 1e-9:
                out.append(row)
        if self.turn_guard_log is not None and len(self.turn_guard_log) < 20:
            self.turn_guard_log.append(dict(rows=len(out), lrl_rows=len(plan), held=held, path_rows=int(end),
                                            start_clear=bool(clear[0]) if len(clear) else None, turns=turns,
                                            handed_to_lrl_at=handed,
                                            final_turn_rad=round(abs(float(np.arctan2(np.sin(final_theta - yaw),
                                                                                      np.cos(final_theta - yaw)))), 3)))
        return np.array(out)


class ChainPolicy(NavThenDoorOpeningPolicy):
    @staticmethod
    def pick_config(config):
        pick = config.model_copy(deep=True, update={"policy_config": config.policy_config.pick_policy_config,
                                                    "task_type": "pick"})
        offset = config.policy_config.pick_pregrasp_offset_m
        if offset is not None:
            # Pregrasp = grasp backed off along the approach axis; GRASP then moves this far + 1 cm straight in.
            pick.policy_config.pregrasp_z_offset = float(offset)
        return pick

    @staticmethod
    def add_auxiliary_objects(config, spec) -> None:
        # Grasp collision bodies for the pick expert (as MolmoSpaces' PickTaskSampler adds them).
        # LRL's door data generation adds no auxiliary objects, so none are added for the door part.
        if config.policy_config.pick_policy_config is None:
            return  # CPU sampler check without the cuRobo experts
        pick_config = ChainPolicy.pick_config(config)
        pick_config.policy_config.policy_cls.add_auxiliary_objects(pick_config, spec)

    def __init__(self, config, task) -> None:
        super().__init__(config, task)
        self._init_chain_state()

    @property
    def opening_policy(self):
        policy = NavThenDoorOpeningPolicy.opening_policy.fget(self)
        self._set_waypoint_tolerance(policy, self.config.policy_config.waypoint_tolerance_joint_door)
        self._install_door_world(policy)
        return policy

    def _base_slabs(self, in_robot_frame: bool, record: dict, from_floor: bool = False,
                    radius: float | None = None, inflate: float = 0.0) -> list[dict]:
        policy_config = self.config.policy_config
        model, data = self.task.env.current_model, self.task.env.current_data
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms = static_collision_geoms(model)
            self._static_geoms_model = model
        cuboids, stats = base_slab_cuboids(
            model, data, self.task.env.robots[0].get_world_pose_tf_mat(), self._static_geoms,
            policy_config.base_obstacle_radius_m if radius is None else radius, policy_config.base_obstacle_top_m,
            policy_config.base_obstacle_min_height_m, policy_config.base_obstacle_max, in_robot_frame,
            from_floor=from_floor, inflate=inflate)
        record["base_obstacles"] = stats  # latest planning call
        record.setdefault("base_obstacles_first", stats)
        record["base_obstacle_calls"] = record.get("base_obstacle_calls", 0) + 1
        return cuboids

    def _door_frame_cuboids(self) -> tuple[list[dict], int]:
        """Static geoms of the doorway being opened (frame; leaf and handle move), robot frame."""
        from molmo_spaces.utils.mj_model_and_data_utils import geom_aabb
        from molmo_spaces.utils.pose import pose_mat_to_7d

        policy_config = self.config.policy_config
        model, data = self.task.env.current_model, self.task.env.current_data
        door = self.config.task_config.door_body_name
        doorway = int(model.body_rootid[model.body(door).id])
        static = self._static_geoms
        world_to_base = np.linalg.inv(np.asarray(self.task.env.robots[0].get_world_pose_tf_mat(), dtype=float))
        cuboids, dropped = [], 0
        for geom in static[model.body_rootid[model.geom_bodyid[static]] == doorway]:
            center, size = geom_aabb(model, data, [int(geom)])
            pose = np.eye(4)
            pose[:3, 3] = center
            pose7 = pose_mat_to_7d(world_to_base @ pose)
            if pose7[2] + size[2] / 2 < policy_config.base_obstacle_min_height_m:  # threshold, not frame
                continue
            if box_overlaps_base(pose7, size):
                dropped += 1
                continue
            cuboids.append(dict(name=f"chain_door_frame_{int(geom)}", pose=pose7.tolist(), dims=size.tolist()))
        return cuboids, dropped

    def _door_leaf_cuboids(self) -> tuple[list[dict], int]:
        """Leaves of the doorway being opened (door_leaf_boxes), robot frame; boxes on the base are left out.

        Every hinged body of the doorway whose joint is not a handle joint: the leaf being opened and, in
        a double doorway, the other leaf (chain m house 3: the base touched it in REACH_PRE_GRASP).
        """
        from molmo_spaces.utils.pose import pose_mat_to_7d

        model, data = self.task.env.current_model, self.task.env.current_data
        door = model.body(self.config.task_config.door_body_name).id
        root = int(model.body_rootid[door])
        leaves = sorted({int(model.jnt_bodyid[j]) for j in range(model.njnt)
                         if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                         and int(model.body_rootid[model.jnt_bodyid[j]]) == root
                         and "handle" not in (model.joint(j).name or "").lower()} | {door})
        world_to_base = np.linalg.inv(np.asarray(self.task.env.robots[0].get_world_pose_tf_mat(), dtype=float))
        cuboids, dropped = [], 0
        boxes = [box for leaf in leaves for box in door_leaf_boxes(model, data, leaf)]
        for body, centre, rotation, dims in boxes:
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rotation, centre
            pose7 = pose_mat_to_7d(world_to_base @ pose)
            if box_overlaps_base(pose7, dims):
                dropped += 1
                continue
            cuboids.append(dict(name=f"chain_door_leaf_{body}", pose=pose7.tolist(), dims=dims.tolist()))
        return cuboids, dropped

    def _install_door_world(self, expert) -> None:
        """Door expert's cuRobo world: every geom it lists, the frame of its door before the grasp, base slabs.

        (1) DoorOpeningPlannerPolicy keys its cuboids by object name, so of the 92-207 geoms it lists
        (walls, objects within 3 m) one per object survived (houses 1 and 13: 81 and 36 kept); the
        names are made unique here. (2) Doorways are structural, so the frame of the door being
        opened is not in the world; in pilot v7 the base or an arm touched it in REACH_PRE_GRASP or
        REACH_GRASP (houses 1, 8, 10, 11, 13). Its static geoms are added until the handle is
        grasped. (3) Base slabs (base_slab_cuboids). Added cuboids that already overlap the base
        box are left out (the start state would be in collision). The world is rebuilt each plan.
        """
        policy_config = self.config.policy_config
        if getattr(expert, "_chain_world", False):
            return
        original = expert._get_cuboid_configs

        def cuboid_configs():
            configs = original()
            try:
                stats = dict(listed=len(configs))
                if getattr(self, "_static_geoms_model", None) is not self.task.env.current_model:
                    self._static_geoms = static_collision_geoms(self.task.env.current_model)
                    self._static_geoms_model = self.task.env.current_model
                if policy_config.door_unique_cuboid_names:
                    seen, kept, renamed, dropped = Counter(), [], 0, 0
                    for item in configs:
                        seen[item["name"]] += 1
                        if seen[item["name"]] > 1:
                            if box_overlaps_base(item["pose"], item["dims"]):
                                dropped += 1
                                continue
                            item = dict(item, name=f"{item['name']}#{seen[item['name']] - 1}")
                            renamed += 1
                        kept.append(item)
                    configs = kept
                    stats.update(renamed=renamed, renamed_dropped=dropped)
                phase = getattr(getattr(expert, "current_phase", None), "name", "")
                if policy_config.door_frame_obstacle and phase in policy_config.door_frame_phases:
                    frame, frame_dropped = self._door_frame_cuboids()
                    configs = configs + frame
                    stats.update(frame=len(frame), frame_dropped=frame_dropped, phase=phase)
                if policy_config.door_leaf_obstacle and phase in policy_config.door_frame_phases:
                    leaf, leaf_dropped = self._door_leaf_cuboids()
                    configs = configs + leaf
                    stats.update(leaf=len(leaf), leaf_dropped=leaf_dropped, phase=phase)
                if policy_config.base_obstacles:
                    configs = configs + self._base_slabs(True, self.door_world)
                stats["total"] = len(configs)
                self.door_world["world"] = stats  # latest planning call
                self.door_world["calls"] = self.door_world.get("calls", 0) + 1
            except Exception as exc:  # plan with what is built so far; recorded
                log.exception("[CHAIN] door world additions failed")
                self.door_world["world_error"] = f"{type(exc).__name__}: {exc}"[:300]
            return configs

        expert._get_cuboid_configs = cuboid_configs
        expert._chain_world = True

    def _install_pick_world(self, expert) -> None:
        """Local cuRobo pick planning with the obstacles MolmoSpaces sends only to its planner server.

        CuroboPickAndPlacePlannerPolicy builds its obstacle list (target, support, objects on the
        support, walls; AABB cuboids in the robot frame) only when it plans through the cuRobo
        server; local planning (server_urls empty, as here) calls _setup_collision_avoidance_config,
        which the pick expert does not define, so pilots v1-v7 planned the pick in an empty world.
        Same list here, plus the base slabs.
        """
        policy_config = self.config.policy_config
        if not policy_config.pick_local_world or hasattr(expert, "_setup_collision_avoidance_config"):
            return

        def setup():
            from curobo.geom.types import Cuboid, WorldConfig

            cuboids = list(self._server_cuboids(expert))
            server = len(cuboids)
            if policy_config.pick_support_per_geom:
                try:
                    cuboids = self._support_per_geom(expert, cuboids)
                except Exception as exc:  # keep the server's list; recorded
                    log.exception("[CHAIN] support split failed")
                    self.pick_result["support_split_error"] = f"{type(exc).__name__}: {exc}"[:300]
            if policy_config.pick_target_per_geom:
                try:
                    cuboids = self._target_per_geom(expert, cuboids)
                except Exception as exc:  # keep the body AABB; recorded
                    log.exception("[CHAIN] target split failed")
                    self.pick_result["target_split_error"] = f"{type(exc).__name__}: {exc}"[:300]
            # A cuboid around the base at the start makes every trajectory invalid (start in collision).
            overlap = [c.name for c in cuboids if box_overlaps_base(c.pose, c.dims)]
            if overlap:
                self.pick_result["start_overlap_dropped"] = overlap[:8]
                cuboids = [c for c in cuboids if c.name not in set(overlap)]
            if policy_config.pick_world_exclude_target:
                # Pregrasp = a grasp checked against the object's mesh, backed off 2 cm (MolmoBot). The
                # target's AABB contains the fingers of most side grasps, so cuRobo found no IK (pick-only
                # c: IK_FAIL in 11 of 15 trials; the same tasks planned without a world). Without the
                # target, though, picks that lifted in c failed (g, houses 1 and 3: the approach is no
                # longer kept off the object), so the default keeps it as one box per geom
                # (pick_target_per_geom).
                target = self.config.task_config.pickup_obj_name
                if any(c.name == target for c in cuboids):
                    cuboids = [c for c in cuboids if c.name != target]
                    self.pick_result["target_excluded"] = True
            if policy_config.base_obstacles:
                try:
                    cuboids += [Cuboid(**c) for c in self._base_slabs(
                        True, self.pick_result, from_floor=policy_config.pick_base_obstacle_from_floor,
                        radius=policy_config.pick_base_obstacle_radius_m,
                        inflate=policy_config.pick_base_slab_inflate_m)]
                except Exception as exc:  # plan with the server's list; recorded
                    log.exception("[CHAIN] pick base obstacles failed")
                    self.pick_result["base_obstacle_error"] = f"{type(exc).__name__}: {exc}"[:300]
            if policy_config.pick_drop_start_penetrations:
                # After contact during execution (pick-only c house 15: a finger 1.3 cm into the vase next
                # to the target) every replan started in collision (INVALID_START_STATE_WORLD_COLLISION).
                try:
                    arm = np.asarray(self.robot_view.get_move_group(f"{expert.arm_side}_arm").joint_pos, dtype=float)
                    start = np.concatenate([np.zeros(3), arm])  # as the expert's planning start (base frame)
                    hits = [(d, n) for d, n, _ in self._sphere_cuboid_distances(expert.planner, start, cuboids)
                            if d < -policy_config.pick_start_penetration_m]
                    if hits:
                        drop = {n for _, n in hits}
                        cuboids = [c for c in cuboids if c.name not in drop]
                        dropped = self.pick_result.setdefault("start_penetration_dropped", [])
                        if len(dropped) < 12:
                            dropped.append([[n, round(d, 4)] for d, n in sorted(hits)][:4])
                except Exception as exc:  # plan with the full world; recorded
                    log.exception("[CHAIN] start penetration check failed")
                    self.pick_result["start_penetration_error"] = f"{type(exc).__name__}: {exc}"[:300]
            world = WorldConfig(cuboid=cuboids)
            expert.planner.motion_gen.update_world(world)
            expert.planner.world_config = world
            self.pick_result["world_cuboids"] = dict(server_list=server, total=len(cuboids))
            self._pick_cuboids = cuboids
            self._install_pick_diagnostics(expert)

        expert._setup_collision_avoidance_config = setup

    def _install_pick_diagnostics(self, expert) -> None:
        """Record cuRobo's verdict on each pick planning batch.

        v10/v11: every pick that was reached ended with 0 plans ("no planned trajectory"), and the
        expert logs only success counts. Per batch: status, smallest goal distance from the base
        origin (robot frame), best position/rotation error, and (first failed batch) whether the
        start state is valid and which world cuboids the robot's spheres already penetrate.
        """
        planner = getattr(expert, "planner", None)
        if planner is None or getattr(planner, "_chain_diagnostics", False):
            return
        original = planner.plan_batch
        batches = self.pick_result.setdefault("plan_batches", [])

        def plan_batch(joint_positions, goal_pose_lists, *args, **kwargs):
            try:
                result = original(joint_positions, goal_pose_lists, *args, **kwargs)
            except RuntimeError as exc:
                # cuRobo's batch result merge (motion_gen _check_none_and_copy_idx) can fail on its own
                # tensors (w house 6: "value tensor of shape [2] cannot be broadcast to [2, 12]"): count
                # the batch as failed so the expert tries its next batch instead of ending the chain.
                if "shape mismatch" not in str(exc):
                    raise
                import torch

                self.pick_result["plan_batch_shape_mismatch"] = self.pick_result.get("plan_batch_shape_mismatch", 0) + 1
                result = types.SimpleNamespace(success=torch.zeros(len(goal_pose_lists), dtype=torch.bool),
                                               status="CUROBO_SHAPE_MISMATCH", position_error=None,
                                               rotation_error=None, optimized_plan=None)
            try:
                status = getattr(result, "status", None)
                goals = np.asarray(goal_pose_lists, dtype=float)
                entry = dict(phase=str(getattr(getattr(expert, "current_phase", None), "name", "")),
                             n=len(goal_pose_lists), success=int(result.success.sum().item()),
                             status=str(getattr(status, "name", status)),
                             goal_dist_m=round(float(np.min(np.linalg.norm(goals[:, :2], axis=1))), 3),
                             goal_z_m=round(float(np.median(goals[:, 2])), 3))
                for key in ("position_error", "rotation_error"):
                    value = getattr(result, key, None)
                    if value is not None and value.numel():
                        entry[key] = round(float(value.min().item()), 4)
                if entry["success"] == 0 and not any("start_valid" in b for b in batches):
                    entry.update(self._pick_start_check(planner, joint_positions[0]))
                if entry["success"] == 0:
                    entry["goals_inside"] = self._goals_inside_cuboids(goals[:, :3])
                if len(batches) < 30:
                    batches.append(entry)
            except Exception as exc:  # diagnostics must not end the chain
                self.pick_result["plan_batch_record_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return result

        planner.plan_batch = plan_batch
        planner._chain_diagnostics = True

    def _goals_inside_cuboids(self, points: np.ndarray, margin: float = 0.03) -> dict[str, int]:
        """World cuboids (robot frame) that contain goal TCP positions, grown by ``margin``: name -> count.

        Pick-only c (stock spheres): most pregrasp batches ended IK_FAIL with a valid start state.
        """
        from scipy.spatial.transform import Rotation

        inside: dict[str, int] = {}
        for cuboid in getattr(self, "_pick_cuboids", []):
            pose = np.asarray(cuboid.pose, dtype=float)
            rotation = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
            local = (points - pose[:3]) @ rotation
            count = int(np.sum(np.all(np.abs(local) <= np.asarray(cuboid.dims, dtype=float) / 2 + margin, axis=1)))
            if count:
                key = str(cuboid.name).split("#")[0][:60]
                inside[key] = max(inside.get(key, 0), count)
        return inside

    def _server_cuboids(self, expert) -> list:
        """The expert's own obstacle list, with the target's support remembered from the first lookup.

        Upstream raises when no support is found below the target (pick-only n, house 26: a replan
        after the target was pushed): get_objects_that_are_on_top_of_object(None).
        """
        env = self.task.env
        om = env.object_managers[env.current_batch_index]
        name = self.config.task_config.pickup_obj_name
        lookup = om.get_support_below

        def support_below(obj, *args, **kwargs):
            found = lookup(obj, *args, **kwargs)
            if obj != name:
                return found
            if found:
                self._pick_support_name = found
                return found
            remembered = getattr(self, "_pick_support_name", None)
            if remembered:
                self.pick_result["support_fallbacks"] = self.pick_result.get("support_fallbacks", 0) + 1
            return remembered

        om.get_support_below = support_below
        try:
            return expert._get_collision_cuboids()
        finally:
            del om.get_support_below  # back to the class method

    def _object_rise(self) -> float:
        """Target height above its start pose (m), the lift test's quantity."""
        env = self.task.env
        obj = env.object_managers[env.current_batch_index].get_object_by_name(self.config.task_config.pickup_obj_name)
        return round(float(obj.position[2] - self.config.task_config.pickup_obj_start_pose[2]), 4)

    def _install_vertical_lift(self, expert) -> None:
        """After LIFT's retreat, raise the gripper straight up by policy.pick_vertical_lift_m.

        MolmoSpaces' LIFT never reaches its own +5 cm branch: a successful grasp makes the reversed GRASP
        motion the LIFT plan, so the object is only pulled back along the approach axis (offset + 1 cm =
        3 cm). From a side grasp that drags it across the support and the lift test (rise >= 1 cm,
        touching only the robot) fails. IK failure here keeps the upstream ending (retreat only).
        policy.pick_lift_skip_retreat: lift straight up right after the grasp, no retreat.
        """
        lift_m = self.config.policy_config.pick_vertical_lift_m
        if not lift_m:
            return
        skip_retreat = self.config.policy_config.pick_lift_skip_retreat
        retreat, grasp = expert._execute_lift_phase, expert._execute_grasp_phase
        state = {"lifting": False}

        def grasp_phase():
            state["lifting"] = False  # every LIFT follows a GRASP: one vertical lift per grasp
            return grasp()

        def lift_phase():
            trajectory = expert.planned_trajectory
            due = trajectory is not None and (expert.trajectory_index >= len(trajectory)
                                              or (skip_retreat and expert.trajectory_index == 0))
            if not state["lifting"] and due and expert._grasping_something():
                state["lifting"] = True
                record = dict(step=int(self.task.num_steps_taken()), rise_after_retreat_m=self._object_rise(),
                              skip_retreat=bool(skip_retreat and expert.trajectory_index == 0))
                group = expert.task.env.current_robot.robot_view.get_move_group(f"{expert.arm_side}_gripper")
                pose = np.array(group.leaf_frame_to_world, dtype=float)
                pose[2, 3] += float(lift_m)
                try:
                    expert.solve_ik(pose)
                    expert.trajectory_index = 0
                    expert.steps_spent_in_waypoint = 0
                except ValueError as exc:
                    record["ik_error"] = str(exc)[:100]
                self.pick_result.setdefault("vertical_lift", []).append(record)
            return retreat()

        expert._execute_grasp_phase = grasp_phase
        expert._execute_lift_phase = lift_phase

    def _install_straight_grasp(self, expert) -> None:
        """GRASP's approach along a straight line: IK every policy.pick_grasp_straight_step_m, seeded by the last.

        Upstream interpolates joints between the pregrasp and the grasp IK solutions, which bends away
        from the line once the offset is longer than 2 cm (pick-only i, 8 cm: house 1 stopped lifting).
        A straight approach lets the pregrasp stand off far enough to clear the target's boxes.
        """
        step_m = self.config.policy_config.pick_grasp_straight_step_m
        if not step_m:
            return
        original = expert.solve_ik
        max_jump = float(self.config.policy_config.pick_grasp_straight_max_jump_rad)

        plan = expert.batch_plan_trajectory

        def batch_plan_trajectory(*args, **kwargs):
            out = plan(*args, **kwargs)
            phase = str(getattr(getattr(expert, "current_phase", None), "name", ""))
            if phase == "PREGRASP":  # world (x, y, yaw) + arm after _transform_traj_to_world_frame
                trajectory = expert.planned_trajectory
                self._pregrasp_goal_q = None if trajectory is None else np.asarray(trajectory[-1], dtype=float)
            return out

        expert.batch_plan_trajectory = batch_plan_trajectory

        def solve_ik(target_pose):
            phase = str(getattr(getattr(expert, "current_phase", None), "name", ""))
            if phase == "GRASP" and self.config.policy_config.pick_grasp_from_plan:
                target_pose = self._grasp_target_from_plan(expert, target_pose)
            if self.config.policy_config.pick_grasp_line_solver == "dls" and phase in ("GRASP", "LIFT"):
                return solve_line_dls(target_pose, phase)
            if phase != "GRASP":
                return original(target_pose)
            robot_view = expert.task.env.current_robot.robot_view
            start = np.array(robot_view.get_move_group(f"{expert.arm_side}_gripper").leaf_frame_to_world, dtype=float)
            target = np.asarray(target_pose, dtype=float)
            count = max(1, int(np.ceil(np.linalg.norm(target[:3, 3] - start[:3, 3]) / float(step_m))))
            config = np.concatenate([np.zeros(3), robot_view.get_move_group(f"{expert.arm_side}_arm").joint_pos])
            trajectory, record = [config.tolist()], dict(segments=count)
            for k in range(1, count + 1):
                pose = target.copy()
                pose[:3, 3] = start[:3, 3] + (target[:3, 3] - start[:3, 3]) * k / count
                joint, _ = expert.planner.ik_solve(goal_pose=expert._target_pose_to_base_frame(pose).tolist(),
                                                   seed_config=config.tolist(), disable_collision=True)
                jump = None if joint is None else float(np.max(np.abs(np.asarray(joint, dtype=float) - config)))
                if joint is None or jump > max_jump:
                    record.update(failed_segment=k, jump=jump)
                    self.pick_result.setdefault("straight_grasp", []).append(record)
                    return original(target_pose)  # upstream joint interpolation
                joint = np.asarray(joint, dtype=float)
                trajectory += expert._interpolate_joint_trajectory(config, joint, num_steps=2)[1:]
                config = joint
            expert._transform_traj_to_world_frame(trajectory)
            expert.planned_trajectory = trajectory
            self.pick_result.setdefault("straight_grasp", []).append(record)

        def solve_line_dls(target_pose, phase):
            env = expert.task.env
            model, data = env.current_model, env.current_data
            robot_view = env.current_robot.robot_view
            arm = robot_view.get_move_group(f"{expert.arm_side}_arm")
            path, record = arm_line_ik(model, data, arm._ee_site_id, arm._joint_ids, arm.joint_pos_limits,
                                       target_pose, float(step_m))
            if path is None and self.config.policy_config.pick_grasp_line_base:
                # The arm alone falls short (pregrasp 8 cm back leaves it nearly stretched): let the base
                # join, checked against the static slabs with the exact base box at every waypoint.
                base_group = robot_view.get_move_group("base")
                base_ok = self._base_clear_fn()
                path, with_base = arm_line_ik(model, data, arm._ee_site_id, arm._joint_ids, arm.joint_pos_limits,
                                              target_pose, float(step_m), base_joint_ids=base_group._joint_ids,
                                              base_weight=self.config.policy_config.pick_grasp_line_base_weight,
                                              base_ok=base_ok)
                record = dict(arm_only=record, **with_base)
            record["phase"] = phase
            n_arm = len(arm._joint_ids)
            arms = [q[:n_arm] for q in path or []]
            jumps = [float(np.max(np.abs(b - a))) for a, b in zip([arm.joint_pos] + arms[:-1], arms)]
            if path is not None and max(jumps) > max_jump:
                record["jump"] = round(max(jumps), 3)
                path = None
            if path is None:  # upstream (cuRobo IK, base free); record how far it moves the base
                record["fallback"] = True
                self.pick_result.setdefault("straight_grasp", []).append(record)
                if self.config.policy_config.pick_grasp_line_no_upstream:
                    raise GraspLineBlocked(f"Could not solve {phase} line (arm and base)")
                original(target_pose)
                base = np.asarray(expert.planned_trajectory, dtype=float)[:, :3]
                record["fallback_base_shift_m"] = round(float(np.max(np.linalg.norm(base[:, :2] - base[0, :2], axis=1))), 3)
                if self.config.policy_config.pick_grasp_line_base:
                    base_ok = self._base_clear_fn()
                    hits = [i for i, b in enumerate(base) if np.linalg.norm(b[:2] - base[0, :2]) > 0.005 and not base_ok(b)]
                    if hits:  # world (x, y, yaw) after _transform_traj_to_world_frame
                        record["fallback_base_collision_at"] = hits[0]
                        expert.planned_trajectory = None
                        raise GraspLineBlocked(f"Could not solve {phase} without driving the base into static geometry")
                return
            start = np.asarray(env.robots[0].get_world_pose_tf_mat(), dtype=float)
            inverse = np.linalg.inv(start)

            def relative(q):
                if len(q) == n_arm:
                    return np.zeros(3)
                x, y, yaw = q[n_arm:n_arm + 3]
                pose = np.eye(4)
                pose[:2, 3] = x, y
                pose[2, 3] = start[2, 3]
                pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
                rel = inverse @ pose
                return np.array([rel[0, 3], rel[1, 3], np.arctan2(rel[1, 0], rel[0, 0])])

            config = np.concatenate([np.zeros(3), arm.joint_pos])
            trajectory = [config.tolist()] + [np.concatenate([relative(q), q[:n_arm]]).tolist() for q in path]
            expert._transform_traj_to_world_frame(trajectory)
            expert.planned_trajectory = trajectory
            record["max_jump"] = round(max(jumps), 3)
            self.pick_result.setdefault("straight_grasp", []).append(record)

        expert.solve_ik = solve_ik
        grasp_phase = expert._execute_grasp_phase

        def guarded_grasp_phase():
            try:
                return grasp_phase()
            except GraspLineBlocked as exc:  # as upstream does when the gripper closes on nothing
                if expert.retry_count > getattr(expert.config.policy_config, "max_planning_reattempts", 3):
                    raise ValueError("Max planning reattempts reached.") from exc
                expert.retry_count += 1
                # Closer pregrasp next time (shorter line): the 8 cm stand-off plus the grown slabs left the
                # arm stretched at the pregrasp, so the line needed the base, and the base was blocked.
                floor = self.config.policy_config.pick_pregrasp_offset_min_m
                pick_policy_config = expert.config.policy_config
                if floor is not None and pick_policy_config.pregrasp_z_offset > floor:
                    pick_policy_config.pregrasp_z_offset = max(float(floor), pick_policy_config.pregrasp_z_offset - 0.03)
                    self.pick_result.setdefault("pregrasp_offsets", []).append(pick_policy_config.pregrasp_z_offset)
                expert.pre_grasp_poses = expert._get_pregrasp_poses()
                expert.current_phase = type(expert.current_phase).PREGRASP
                expert.planned_trajectory = None
                expert.trajectory_index = 0
                expert.steps_spent_in_waypoint = 0
                expert.grasping_timesteps = 0
                self.pick_result["grasp_line_back_to_pregrasp"] = self.pick_result.get("grasp_line_back_to_pregrasp", 0) + 1
                return {}

        expert._execute_grasp_phase = guarded_grasp_phase

    def _grasp_target_from_plan(self, expert, target_pose):
        """Upstream's GRASP target moved onto the planned pregrasp: TCP (MuJoCo FK) at the PREGRASP plan's
        last waypoint, pushed along its z by pregrasp_z_offset + 1 cm, as upstream does from the actual TCP."""
        goal = getattr(self, "_pregrasp_goal_q", None)
        actual = np.asarray(target_pose, dtype=float)
        if goal is None:
            self.pick_result.setdefault("grasp_from_plan", []).append(dict(used=False, why="no plan"))
            return target_pose
        env = expert.task.env
        model, data = env.current_model, env.current_data
        robot_view = env.current_robot.robot_view
        arm, base = robot_view.get_move_group(f"{expert.arm_side}_arm"), robot_view.get_move_group("base")
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        n_base = len(base._joint_ids)
        scratch.qpos[model.jnt_qposadr[list(base._joint_ids)]] = goal[:n_base]
        scratch.qpos[model.jnt_qposadr[list(arm._joint_ids)]] = goal[n_base:n_base + len(arm._joint_ids)]
        mujoco.mj_kinematics(model, scratch)
        pose = np.eye(4)
        pose[:3, :3] = scratch.site_xmat[arm._ee_site_id].reshape(3, 3)
        pose[:3, 3] = scratch.site_xpos[arm._ee_site_id]
        pose[:3, 3] += pose[:3, 2] * (expert.config.policy_config.pregrasp_z_offset + 0.01)
        cos = np.clip((np.trace(pose[:3, :3].T @ actual[:3, :3]) - 1) / 2, -1.0, 1.0)
        record = dict(pos_m=round(float(np.linalg.norm(pose[:3, 3] - actual[:3, 3])), 4),
                      rot_deg=round(float(np.degrees(np.arccos(cos))), 2))
        record["used"] = record["pos_m"] <= float(self.config.policy_config.pick_grasp_from_plan_cap_m)
        self.pick_result.setdefault("grasp_from_plan", []).append(record)
        return pose if record["used"] else target_pose

    def _base_clear_fn(self):
        """(x, y, yaw) -> True if the base box keeps 2 cm from every static slab near the current pose."""
        policy_config = self.config.policy_config
        env = self.task.env
        model, data = env.current_model, env.current_data
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
        start = np.asarray(env.robots[0].get_world_pose_tf_mat(), dtype=float)
        radius = policy_config.pick_base_obstacle_radius_m or policy_config.base_obstacle_radius_m
        slabs, _ = base_slab_cuboids(model, data, start, self._static_geoms, radius, policy_config.base_obstacle_top_m,
                                     policy_config.base_obstacle_min_height_m, policy_config.base_obstacle_max,
                                     in_robot_frame=False, from_floor=True)
        centres = np.array([c["pose"][:3] for c in slabs]).reshape(-1, 3)
        dims = np.array([c["dims"] for c in slabs]).reshape(-1, 3)
        z0 = float(start[2, 3])

        def overlaps(base, margins):
            x, y, yaw = (float(v) for v in base[:3])
            rot = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
            local = (centres - np.array([x, y, z0])) @ rot  # slab centres in the base frame
            return [oriented_box_overlaps_base(c, rot.T, d, m) for c, d, m in zip(local, dims, margins)]

        # 2 cm clearance, except from slabs the base already stands within 2 cm of (no penetration there):
        # w house 11 started 1-2 cm from a counter, so every base move failed the 2 cm test.
        start_xy_yaw = (start[0, 3], start[1, 3], np.arctan2(start[1, 0], start[0, 0]))
        margins = [0.0 if near else 0.02 for near in overlaps(start_xy_yaw, [0.02] * len(dims))]

        def clear(base):
            return not any(overlaps(base, margins))

        return clear

    def _object_contact_counts(self) -> tuple[int, int, float]:
        """Contacts of the target with the robot and with anything else; deepest robot contact (m)."""
        env = self.task.env
        model, data = env.current_model, env.current_data
        obj = env.object_managers[env.current_batch_index].get_object_by_name(self.config.task_config.pickup_obj_name)
        root = int(model.body_rootid[obj.body_id])
        robot_root = int(model.body_rootid[int(self.robot_view.base.root_body_id)])
        robot = other = 0
        depth = 0.0
        for i in range(data.ncon):
            contact = data.contact[i]
            roots = [int(model.body_rootid[model.geom_bodyid[g]]) for g in (contact.geom1, contact.geom2)]
            if (roots[0] == root) != (roots[1] == root):
                if (roots[1] if roots[0] == root else roots[0]) == robot_root:
                    robot += 1
                    depth = min(depth, float(contact.dist))
                else:
                    other += 1
        return robot, other, depth

    def _trace_grasp(self, expert, action) -> None:
        """One row per step from GRASP on (policy.pick_grasp_trace).

        [step, phase, gripper joint, gripper command, rise m, vz m/s, |v| m/s, robot contacts, other
        contacts, deepest robot contact m]. Pick-only n: failed lifts ended with the object in the air
        touching nothing (house 11: 8 cm up), the gripper part-closed.
        """
        if not self.config.policy_config.pick_grasp_trace:
            return
        phase = str(getattr(getattr(expert, "current_phase", None), "name", ""))
        trace = self.pick_result.setdefault("grasp_trace", [])
        if phase not in ("GRASP", "LIFT", "DONE") or len(trace) >= 120:
            return
        env = self.task.env
        model, data = env.current_model, env.current_data
        obj = env.object_managers[env.current_batch_index].get_object_by_name(self.config.task_config.pickup_obj_name)
        robot, other, depth = self._object_contact_counts()
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(obj.body_id), velocity, 0)
        gripper = self.robot_view.get_move_group(f"{expert.arm_side}_gripper").joint_pos
        command = (action or {}).get(f"{expert.arm_side}_gripper")
        command = None if command is None else round(float(np.asarray(command, dtype=float).ravel()[0]), 1)
        trace.append([int(self.task.num_steps_taken()), phase[0], round(float(gripper[0]), 4), command,
                      self._object_rise(), round(float(velocity[5]), 3), round(float(np.linalg.norm(velocity[3:])), 3),
                      robot, other, round(depth, 4)])

    def _lift_state(self) -> dict:
        """Why the lift test failed: object rise, what the object touches, what the gripper holds.

        Pick-only l: several picks planned and ran to the end with the gripper not fully closed,
        yet the object was not lifted (test: rise >= 1 cm and touching only the robot).
        """
        env = self.task.env
        model, data = env.current_model, env.current_data
        om = env.object_managers[env.current_batch_index]
        name = self.config.task_config.pickup_obj_name
        obj = om.get_object_by_name(name)
        rise = float(obj.position[2] - self.config.task_config.pickup_obj_start_pose[2])
        moved = float(np.linalg.norm(np.asarray(obj.position[:2]) - np.asarray(self.config.task_config.pickup_obj_start_pose[:2])))
        target_root = int(model.body_rootid[obj.body_id])
        touches, fingers = {}, {}
        for i in range(data.ncon):
            contact = data.contact[i]
            bodies = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            roots = [int(model.body_rootid[b]) for b in bodies]
            names = [model.body(b).name for b in bodies]
            if (roots[0] == target_root) != (roots[1] == target_root):
                key = (names[1] if roots[0] == target_root else names[0]).removeprefix("robot_0/")[:50]
                touches[key] = round(min(touches.get(key, np.inf), float(contact.dist)), 4)
            for k in (0, 1):
                if names[k].startswith("robot_0/ee_finger"):
                    other = model.body(int(model.body_rootid[bodies[1 - k]])).name
                    fingers[names[k].removeprefix("robot_0/")] = other[:50]
        arm = self._pick_policy.arm_side
        gripper = np.asarray(self.robot_view.get_move_group(f"{arm}_gripper").joint_pos, dtype=float)
        return dict(rise_m=round(rise, 4), xy_moved_m=round(moved, 4), object_touches=touches,
                    finger_contacts=fingers, gripper=np.round(gripper, 4).tolist())

    def _pick_start_check(self, planner, joint_position) -> dict:
        """cuRobo's start-state check, and the world cuboids the start spheres penetrate (deepest first)."""
        import torch
        from curobo.types.robot import JointState

        motion_gen = planner.motion_gen
        position = planner.tensor_args.to_device(torch.tensor([list(joint_position)], dtype=torch.float32))
        state = JointState.from_position(position, joint_names=planner.joint_names)
        state = state.get_ordered_joint_state(motion_gen.kinematics.joint_names)
        valid, status = motion_gen.check_start_state(state)
        out = dict(start_valid=bool(valid), start_status=str(getattr(status, "name", status)))
        worst = [(round(d, 4), n, link) for d, n, link in
                 self._sphere_cuboid_distances(planner, joint_position, getattr(self, "_pick_cuboids", [])) if d < 0.02]
        out["start_penetrations"] = [[name, link, depth] for depth, name, link in sorted(worst)[:6]]
        return out

    @staticmethod
    def _sphere_cuboid_distances(planner, joint_position, cuboids) -> list[tuple[float, str, str]]:
        """Per cuboid: smallest signed distance (m) from the robot's cuRobo spheres, name, closest link."""
        import torch
        from curobo.types.robot import JointState
        from scipy.spatial.transform import Rotation

        motion_gen = planner.motion_gen
        position = planner.tensor_args.to_device(torch.tensor([list(joint_position)], dtype=torch.float32))
        state = JointState.from_position(position, joint_names=planner.joint_names)
        state = state.get_ordered_joint_state(motion_gen.kinematics.joint_names)
        spheres = motion_gen.kinematics.get_state(state.position).link_spheres_tensor.view(-1, 4).cpu().numpy()
        names = {}
        try:
            kin = motion_gen.kinematics.kinematics_config
            index_to_name = {v: k for k, v in kin.link_name_to_idx_map.items()}
            names = {i: index_to_name.get(int(l), str(int(l))) for i, l in enumerate(kin.link_sphere_idx_map.cpu().numpy())}
        except Exception:
            pass
        used = spheres[:, 3] > 0
        out = []
        for cuboid in cuboids:
            pose = np.asarray(cuboid.pose, dtype=float)
            rotation = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
            local = (spheres[:, :3] - pose[:3]) @ rotation
            q = np.abs(local) - np.asarray(cuboid.dims, dtype=float) / 2
            distance = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0) - spheres[:, 3]
            distance[~used] = np.inf
            k = int(np.argmin(distance))
            out.append((float(distance[k]), str(cuboid.name), names.get(k, str(k))))
        return out

    def _target_per_geom(self, expert, cuboids: list) -> list:
        """Replace the target's body AABB by one AABB per collidable geom of the object (it moves, so all geoms).

        Pick-only i (pregrasp backed off 8 cm): house 4's vase still held all four pregrasp TCP points
        of each batch inside its body AABB (IK_FAIL). Per geom (convex pieces), the box follows the shape.
        """
        from curobo.geom.types import Cuboid
        from molmo_spaces.utils.mj_model_and_data_utils import descendant_geoms, geom_aabb
        from molmo_spaces.utils.pose import pose_mat_to_7d

        env = self.task.env
        model, data = env.current_model, env.current_data
        om = env.object_managers[env.current_batch_index]
        name = self.config.task_config.pickup_obj_name
        if not any(c.name == name for c in cuboids):
            return cuboids
        body = om.get_object_by_name(name).body_id
        geoms = [g for g in descendant_geoms(model, body, visual_only=False)
                 if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0]
        if not geoms:
            return cuboids
        world_to_base = np.linalg.inv(np.asarray(env.robots[0].get_world_pose_tf_mat(), dtype=float))
        parts = []
        for geom in geoms:
            center, size = geom_aabb(model, data, [int(geom)])
            pose = np.eye(4)
            pose[:3, 3] = center
            parts.append(Cuboid(name=f"{name}#{int(geom)}", pose=pose_mat_to_7d(world_to_base @ pose).tolist(),
                                dims=np.maximum(size, 1e-3).tolist()))
        self.pick_result["target_split"] = dict(geoms=len(parts))
        return [c for c in cuboids if c.name != name] + parts

    def _support_per_geom(self, expert, cuboids: list) -> list:
        """Replace the support's whole-body AABB by one AABB per collidable static geom.

        The body AABB of a table or counter reaches from the floor to its top, so a base standing
        under the top's overhang starts inside it (v10 house 13: 507 free grasps, 4 mm approach error,
        0 of 16 pregrasp plans). Per geom, the space under the top stays free.
        """
        from curobo.geom.types import Cuboid
        from molmo_spaces.policy.solvers.object_manipulation.curobo_pick_and_place_planner_policy import (
            RECEPTACLE_TYPES_THOR,
        )
        from molmo_spaces.utils.mj_model_and_data_utils import geom_aabb
        from molmo_spaces.utils.pose import pose_mat_to_7d

        env = self.task.env
        model, data = env.current_model, env.current_data
        om = env.object_managers[env.current_batch_index]
        support = (om.get_support_below(self.config.task_config.pickup_obj_name, RECEPTACLE_TYPES_THOR)
                   or getattr(self, "_pick_support_name", None))
        if not support:
            return cuboids
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
        root = int(model.body_rootid[om.get_object_by_name(support).body_id])
        static = self._static_geoms
        geoms = static[model.body_rootid[model.geom_bodyid[static]] == root]
        if len(geoms) == 0:
            return cuboids
        world_to_base = np.linalg.inv(np.asarray(env.robots[0].get_world_pose_tf_mat(), dtype=float))
        parts = []
        for geom in geoms:
            center, size = geom_aabb(model, data, [int(geom)])
            pose = np.eye(4)
            pose[:3, 3] = center
            parts.append(Cuboid(name=f"{support}#{int(geom)}", pose=pose_mat_to_7d(world_to_base @ pose).tolist(),
                                dims=np.maximum(size, 1e-3).tolist()))
        self.pick_result["support_split"] = dict(support=support, geoms=len(parts))
        return [c for c in cuboids if c.name != support] + parts

    def _set_waypoint_tolerance(self, expert, joint_tolerance: float | None = None) -> None:
        """Per-group "waypoint reached" tolerance for the cuRobo experts (theirs: 0.0275 on every joint).

        Pilot v4 waypoint timeouts: the arm tracked exactly but the position-controlled holonomic base
        stayed 2.9-3.7 cm behind base waypoints (pick pregrasp, door), and while pulling a door
        (randomised stiffness and damping) the arm stayed 0.029-0.038 rad behind. Each timeout
        replanned the same motion from scratch until the expert gave up.

        The last waypoint of a plan keeps the experts' own joint tolerance for up to
        final_waypoint_settle_steps: _execute_trajectory first skips every waypoint already within
        tolerance, so with a loose tolerance the last waypoints of a reach were never commanded and
        the arm stopped up to ~0.1 rad per joint short of the grasp pose (v11 house 6: the gripper
        closed on nothing at the same handle target until the door stage cap). Not while the door
        is being pulled or pushed (the arm lags under load there).
        """
        policy_config = self.config.policy_config
        base_tol = policy_config.waypoint_tolerance_base
        arm_tol = policy_config.waypoint_tolerance_joint if joint_tolerance is None else joint_tolerance
        if base_tol is None or getattr(expert, "_chain_waypoint_tolerance", False):
            return

        def reached(waypoint, tolerance=None):
            current = np.asarray(expert._get_current_joint_positions(), dtype=float)
            trajectory = getattr(expert, "planned_trajectory", None)
            final = bool(trajectory) and waypoint is trajectory[-1]
            phase = str(getattr(getattr(expert, "current_phase", None), "name", ""))
            waypoint = np.asarray(waypoint, dtype=float)
            joint_tol = arm_tol
            if phase == "OPEN_DOOR" and policy_config.waypoint_tolerance_joint_open is not None:
                joint_tol = policy_config.waypoint_tolerance_joint_open
            settle = min(policy_config.final_waypoint_settle_steps,
                         getattr(expert.config.policy_config, "max_steps_per_waypoint", 10) - 2)
            if (final and phase not in policy_config.final_waypoint_loose_phases
                    and expert.steps_spent_in_waypoint < settle):
                joint_tol = min(arm_tol, policy_config.final_waypoint_tolerance_joint)
            limits = np.full(len(waypoint), joint_tol)
            base = expert.planner_joint_ranges.get("base")
            if base is not None:
                limits[base[0]:base[1]] = base_tol
            return bool(np.all(np.abs(current[: len(waypoint)] - waypoint) < limits))

        expert._is_waypoint_reached = reached
        expert._chain_waypoint_tolerance = True

    def _init_chain_state(self) -> None:
        self.stage = ChainStage.NAVIGATE_DOOR
        self._pick_policy = None
        self._pick_arm_side: str | None = None  # kept after the pick expert is released (done action)
        self._pick_support_name = None
        self._pick_gripper_command = None
        self._pick_hold_targets: dict[str, np.ndarray] = {}
        self.stage_steps: dict[str, int] = {}
        self.stage_entry_step: dict[str, int] = {}
        self.failure_stage: str | None = None
        self.failure_reason: str | None = None
        self.failure_state: dict[str, Any] = {}
        self.door_result: dict[str, Any] = {}
        self.door_world: dict[str, Any] = {}  # door expert's cuRobo world additions (door_result is rebuilt)
        self.pick_result: dict[str, Any] = {}
        self.approach_error: dict[str, float] = {}
        self.waypoint_timeouts: list[dict[str, Any]] = []
        self.timeout_record_error: str | None = None
        self._stage_counter = 0
        self._door_phases_checked = False
        self.nav_policy.goal_override = None
        self._navigation_grid_ready = False
        self._door_pass: dict[str, Any] = {}
        self.door_grasp: dict[str, Any] = {}
        self.park_errors: list[dict[str, Any]] = []
        self._park: dict[str, Any] | None = None
        self._park_stage = self._choose_park_error_stage()
        # Natural-failure recovery (policy.retry_stages)
        self.attempts: list[dict[str, Any]] = []  # failed attempts, in order
        self.stage_log: list[list] = [[ChainStage.NAVIGATE_DOOR.value, 0]]  # [stage, step] at every stage entry
        self._recover: dict[str, Any] | None = None
        self._approach_override: np.ndarray | None = None  # pick retry: approach pose used instead of the sampled one
        self._door_reference: np.ndarray | None = None  # where the first door navigation ended (x, y, yaw)
        self._attempt_start = {"door": 0, "pick": None}  # step at which the current attempt of each kind began
        self._cap_base = {"door": 0, "pick": 0}  # stage_steps at the attempt start: step caps count per attempt
        self._install_nav_turn_guard()
        self._apply_door_tcp_offset()

    def _apply_door_tcp_offset(self) -> None:
        """policy.door_tcp_offset_by_asset: grasp depth of the door expert for this episode's door asset."""
        policy_config = self.config.policy_config
        if not policy_config.door_tcp_offset_by_asset:
            return
        task_config = self.task.exp_config.task_config
        door = task_config.door_body_name
        asset = None
        try:
            for entry in (self.task.env.current_scene_metadata or {}).get("objects", {}).values():
                if door in entry.get("name_map", {}).get("bodies", {}):
                    asset = entry.get("asset_id")
                    break
        except Exception as error:  # record and keep the upstream value
            self.door_grasp = dict(door=door, error=f"{type(error).__name__}: {error}"[:200])
            return
        offset = float(policy_config.door_tcp_offset_by_asset.get(asset, policy_config.door_tcp_offset_default))
        task_config.additional_tcp_offset_distance = offset
        self.door_grasp = dict(door=door, asset=asset, tcp_offset_m=offset)

    def _install_nav_turn_guard(self) -> None:
        """policy.nav_turn_guard: the navigation plan turns the base only where it has room (ChainNavPolicy)."""
        nav, policy_config = self.nav_policy, self.config.policy_config
        if not policy_config.nav_turn_guard:
            nav.turn_clearance = None
            return

        def clearance(xy) -> float:
            model, data = self.task.env.current_model, self.task.env.current_data
            if getattr(self, "_static_geoms_model", None) is not model:
                self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
            return static_clearance(model, data, self._static_geoms, xy, float(self.robot_view.base.pose[2, 3]),
                                    policy_config.base_obstacle_top_m, policy_config.base_obstacle_min_height_m)

        nav.turn_clearance = clearance
        nav.turn_clearance_m = float(policy_config.turn_clearance_m)
        nav.turn_guard_start_only = bool(policy_config.nav_turn_guard_start_only)
        nav.turn_guard_log = self.pick_result.setdefault("nav_turn_guard", [])

    def reset(self):
        super().reset()
        self._init_chain_state()

    # ---- phases -----------------------------------------------------------------------
    def _door_stage(self) -> ChainStage:
        return {NavThenDoorOpeningPhase.NAVIGATE: ChainStage.NAVIGATE_DOOR,
                NavThenDoorOpeningPhase.FINAL_ALIGN: ChainStage.FINAL_ALIGN}.get(self.current_phase,
                                                                                 ChainStage.DOOR_OPENING)

    def get_phase(self) -> str:
        if self.stage in (ChainStage.NAVIGATE_DOOR, ChainStage.FINAL_ALIGN, ChainStage.DOOR_OPENING):
            if self.current_phase == NavThenDoorOpeningPhase.DONE:
                return ChainStage.DOOR_OPENING.value
            return super().get_phase() if self.current_phase == NavThenDoorOpeningPhase.DOOR_OPENING \
                else self._door_stage().value
        if self.stage == ChainStage.PICK:
            if self._pick_policy is None:
                return "pick:delegate"
            return f"pick:{self._pick_policy.get_phase().value}"
        return self.stage.value

    def get_all_phases(self) -> dict[str, int]:
        return all_phase_ids()

    @property
    def is_done(self) -> bool:
        return self.stage == ChainStage.DONE

    def planners(self) -> dict[str, Any]:
        planners = super().planners()
        if self._pick_policy is not None:
            planners["pick"] = self._pick_policy.planners
        return planners

    def chain_record(self) -> dict[str, Any]:
        return dict(stage_reached=self.stage.value, failure_stage=self.failure_stage,
                    failure_reason=self.failure_reason, stage_steps=dict(self.stage_steps),
                    stage_entry_step=dict(self.stage_entry_step),
                    door_result=self.door_result, door_world=self.door_world, pick_result=self.pick_result,
                    approach_error=self.approach_error, waypoint_timeouts=self.waypoint_timeouts,
                    timeout_record_error=self.timeout_record_error, failure_state=self.failure_state,
                    door_grasp=self.door_grasp, park_errors=self.park_errors, attempts=self.attempts,
                    stage_log=self.stage_log)

    def get_info(self) -> dict:
        info = super().get_info()
        info["chain_stage"] = self.stage.value
        info["chain_failure_stage"] = self.failure_stage
        info["chain_failure_reason"] = self.failure_reason
        return info

    # ---- helpers ------------------------------------------------------------------------
    @property
    def robot_view(self):
        return self.task.env.current_robot.robot_view

    def _enter(self, stage: ChainStage) -> None:
        log.info("[CHAIN] %s -> %s at step %d", self.stage.value, stage.value, self.task.num_steps_taken())
        self.stage = stage
        self._stage_counter = 0
        self.stage_entry_step[stage.value] = int(self.task.num_steps_taken())
        self.stage_log.append([stage.value, int(self.task.num_steps_taken())])
        if stage == ChainStage.DONE:
            self._release_experts()

    def _release_experts(self) -> None:
        """Drop the cuRobo experts that have finished and give their GPU memory back.

        The door expert holds two cuRobo planners (left and right arm) and the pick expert adds a
        third; on 16 GB GPUs the three do not fit together (CUDA out of memory in pilot 7055439).
        The door expert is dropped once the door stage ends, the pick expert when the chain ends.
        """
        self._opening_policy = None
        if self.stage == ChainStage.DONE:
            if self._pick_policy is not None:
                self._pick_arm_side = getattr(self._pick_policy, "arm_side", None)
            self._pick_policy = None
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _gpu_free_gb() -> float | None:
        try:
            import torch
        except ImportError:
            return None
        if not torch.cuda.is_available():
            return None
        free, _ = torch.cuda.mem_get_info()
        return round(free / 1e9, 2)

    def _count(self) -> None:
        key = self.get_phase().split(":")[0]
        self.stage_steps[key] = self.stage_steps.get(key, 0) + 1

    def _fail(self, stage: ChainStage, reason: str, **metadata):
        # Stage and reason go to get_info and the chain record, not into the action: the environment
        # converts every action value to float (a string here raised ValueError in pilot 7055439).
        kind = self._retry_kind(stage, reason)
        if kind is not None:
            return self._start_recover(kind, stage, reason, metadata)
        if self.config.policy_config.retry_stages and self._attempt_kind(stage) is not None:
            try:  # the last failed attempt, not retried (no retry left, reason not retryable, object fell)
                self._attempt_record(self._attempt_kind(stage), stage, reason, metadata, retried=False)
            except Exception as exc:  # the record must not change how the chain ends
                self.attempts.append(dict(error=f"{type(exc).__name__}: {exc}"[:200]))
        log.warning("[CHAIN] failed in %s: %s", stage.value, reason)
        self.failure_stage, self.failure_reason = stage.value, reason
        try:  # what the robot touches when the chain fails (v9: navigation stuck after the door)
            pose = np.asarray(self.task.env.robots[0].get_world_pose_tf_mat(), dtype=float)
            self.failure_state = dict(contacts=self._robot_contacts(),
                                      base_xy_yaw=[round(float(pose[0, 3]), 3), round(float(pose[1, 3]), 3),
                                                   round(float(np.arctan2(pose[1, 0], pose[0, 0])), 3)])
        except Exception as exc:
            self.failure_state = dict(error=f"{type(exc).__name__}: {exc}"[:200])
        self._enter(ChainStage.DONE)
        return self._done_action(chain_success=False, **metadata)

    # ---- stages -------------------------------------------------------------------------
    def _after_door(self, door_action: dict[str, Any]):
        door_action = {k: v for k, v in door_action.items() if k != "done"}
        opened = bool(self.task.door_open_now())
        self.door_result = dict(opened=opened, open_fraction=float(self.task.get_door_open_percentage()),
                                navigation_succeeded=self.navigation_succeeded,
                                **{k: v for k, v in door_action.items() if np.isscalar(v) or v is None})
        if self._opening_policy is not None:
            self.door_result["planning_failures"] = int(getattr(self._opening_policy, "planning_failures", 0))
            self.door_result["replans"] = int(getattr(self._opening_policy, "retry_count", 0))
        self._release_experts()  # the door expert is not used again
        if not opened:
            if self.navigation_succeeded is False and "handoff_success" not in door_action:
                reason = "navigation_failed"
            elif door_action.get("handoff_success") is False:
                reason = "handoff_failed"
            elif door_action.get("opening_success") is False:
                reason = "opening_planner_failed"
            elif self.door_result.get("planning_failures", 0) > 0:
                reason = "door_planning_failed"  # expert stops after repeated cuRobo failures
            else:
                reason = "door_not_open"
            return self._fail(ChainStage.DOOR_OPENING, reason)
        self.task.chain_door_opened = True
        self._enter(ChainStage.RETRACT)
        return self._retract_action()

    def _arm_home_step(self) -> tuple[dict, float]:
        """One step of both arms towards ARM_HOME with the grippers open; returns (action, largest joint error)."""
        policy_config = self.config.policy_config
        action = self.robot_view.get_noop_ctrl_dict()
        error = 0.0
        for side in ("left", "right"):
            current = np.asarray(self.robot_view.get_move_group(f"{side}_arm").joint_pos, dtype=float)
            delta = ARM_HOME - current
            error = max(error, float(np.max(np.abs(delta))))
            step = np.clip(delta, -policy_config.retract_max_step_rad, policy_config.retract_max_step_rad)
            action[f"{side}_arm"] = current + step
            action[f"{side}_gripper"] = -100.0  # open, as the cuRobo experts command it
        return action, error

    def _retract_action(self):
        policy_config = self.config.policy_config
        action, error = self._arm_home_step()
        if error <= policy_config.retract_tolerance_rad or self._stage_counter >= policy_config.retract_max_steps:
            if error > policy_config.retract_tolerance_rad:
                log.warning("[CHAIN] retract timed out with %.3f rad left; continuing", error)
            if self._start_door_pass():
                return self._door_pass_action()
            self._start_object_navigation()
            return self._object_navigation_action()
        self._stage_counter += 1
        return action

    def _prepare_navigation_grid(self) -> None:
        """Once per chain after the door: block the opened leaf in LRL's A* grid, keep the unblocked one."""
        if getattr(self, "_navigation_grid_ready", False):
            return
        self._navigation_grid_ready = True
        self._unblocked_grid = self.nav_policy.nav_planner.downscaled_grid.copy()
        if self.config.policy_config.block_door_leaf and self.task.has_door:
            try:
                self._block_door_leaf()
            except Exception as exc:  # navigate without the leaf rather than lose the chain; recorded
                log.exception("[CHAIN] could not block the door leaf")
                self.pick_result["door_leaf_error"] = f"{type(exc).__name__}: {exc}"[:300]
        if not self.task.uses_door:
            try:
                self._block_closed_door_leaves()
            except Exception as exc:  # recorded; the sampler already keeps the route out of closed doors
                log.exception("[CHAIN] could not block the closed doors")
                self.pick_result["closed_doors_error"] = f"{type(exc).__name__}: {exc}"[:300]

    def _block_closed_door_leaves(self) -> None:
        """navigate>pick: every door leaf (all closed) as an A* obstacle.

        LRL's A* grid comes from the static scene, so a closed doorway looks free. The start sampler keeps
        the route inside rooms joined by openings without a leaf; this keeps A* from cutting through a
        closed door anyway. Points along each leaf box's long horizontal axis, door_leaf_clearance_m around.
        """
        planner = self.nav_policy.nav_planner
        env = self.task.env
        model, data = env.current_model, env.current_data
        names = env.object_managers[env.current_batch_index].find_door_names()
        grid = planner.downscaled_grid.copy()
        radius = int(np.ceil(self.config.policy_config.door_leaf_clearance_m / planner.grid_spacing))
        rows, cols = np.ogrid[: grid.shape[0], : grid.shape[1]]
        z = float(self.robot_view.base.pose[2, 3])
        blocked = 0
        for name in names:
            for _, centre, rotation, dims in door_leaf_boxes(model, data, model.body(name).id):
                length, i = max((float(dims[k] * np.linalg.norm(rotation[:2, k])), k) for k in range(3))
                axis = rotation[:2, i] / max(float(np.linalg.norm(rotation[:2, i])), 1e-9)
                count = max(2, int(np.ceil(length / (planner.grid_spacing / 2))) + 1)
                for t in np.linspace(-0.5, 0.5, count):
                    xy = centre[:2] + t * length * axis
                    r, c = planner.discretize_location(np.array([xy[0], xy[1], z]))
                    disk = (rows - r) ** 2 + (cols - c) ** 2 <= radius ** 2
                    blocked += int(np.count_nonzero(grid & disk))
                    grid[disk] = False
        planner._downscaled_grid = grid
        planner._dt = None  # distance transform and graph are rebuilt from the new grid
        planner._graph = None
        self.pick_result["closed_doors_blocked"] = len(names)
        self.pick_result["closed_door_cells_blocked"] = blocked

    def _keep_connected(self, goal: np.ndarray, z: float) -> bool:
        """Undo the leaf block if it cuts the robot off from ``goal``; False if still not connected."""
        if self._grid_connected(goal, z):
            return True
        if (self.pick_result.get("door_leaf_cells_blocked") or self.pick_result.get("closed_door_cells_blocked")) \
                and not self.pick_result.get("door_leaf_block_reverted"):
            # The grid is already shrunk by the robot radius, so the blocked leaf can close the doorway
            # or enclose the robot (v10 house 1: 345 cells, "not reachable"): navigate without it.
            planner = self.nav_policy.nav_planner
            planner._downscaled_grid = self._unblocked_grid.copy()
            planner._dt = None
            planner._graph = None
            self.pick_result["door_leaf_block_reverted"] = True
            return self._grid_connected(goal, z)
        return False

    def _doorway_axes(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Centre (x, y), unit normal, and width of the opened doorway.

        From the static geoms of the door's root body (frame posts and header; leaf and handle move).
        The normal points away from the robot, or with policy.pass_door_toward_pick towards the pick
        approach pose (the robot can already be through: a pushed door).
        """
        from molmo_spaces.utils.mj_model_and_data_utils import geom_aabb

        model, data = self.task.env.current_model, self.task.env.current_data
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
        doorway = int(model.body_rootid[model.body(self.config.task_config.door_body_name).id])
        static = self._static_geoms
        frame = static[model.body_rootid[model.geom_bodyid[static]] == doorway]
        if len(frame) == 0:
            raise ValueError("doorway has no static geoms")
        center, size = geom_aabb(model, data, [int(g) for g in frame])
        thin = int(np.argmin(size[:2]))
        normal = np.zeros(2)
        normal[thin] = 1.0
        approach = self._approach_pose()
        if self.config.policy_config.pass_door_toward_pick and approach is not None:
            if np.dot(np.asarray(approach, dtype=float)[:2] - center[:2], normal) < 0:
                normal = -normal
        elif np.dot(self._base_xy_yaw()[0] - center[:2], normal) > 0:
            normal = -normal
        return center[:2], normal, float(size[1 - thin])

    def _start_door_pass(self) -> bool:
        """Cross the doorway straight along its normal before planning to the object.

        LRL's A* treats the robot as a 0.35 m disc, so in a 0.9 m doorway the base centre has a
        0.2 m band; the RB-Y1 base corners reach 0.47 m and the arms stick out, so paths that cross
        at an angle caught the frame (v9 house 3 twice, v10 house 3: base and shoulder links in
        contact, "failure to progress"). A* drives to a point in front of the doorway centre, then
        the base drives straight through to a point behind it.
        """
        policy_config = self.config.policy_config
        self._prepare_navigation_grid()
        if not policy_config.pass_door:
            return False
        record = self.pick_result.setdefault("door_pass", {})
        try:
            center, normal, width = self._doorway_axes()
            z = float(self.robot_view.base.pose[2, 3])
            if policy_config.pass_door_gap:
                # Cross through the middle of the free gap (leaves, handles, frame) rather than the
                # centre of the frame: a double door's other leaf can stay closed (v11 houses 3, 6).
                model, data = self.task.env.current_model, self.task.env.current_data
                depth = max(policy_config.pass_door_offsets_m) + 0.4  # base reaches 0.39 m ahead
                gap = doorway_gap(model, data, center, normal, depth, z)
                tangent = np.array([-normal[1], normal[0]])
                record["frame_center"] = np.round(center, 3).tolist()
                if gap is None:
                    record["gap_m"] = 0.0
                else:
                    record["gap_m"] = round(gap[1] - gap[0], 3)
                    record["gap_shift_m"] = round(float(np.mean(gap)), 3)
                    center = center + float(np.mean(gap)) * tangent
            entry = exit_ = None
            for offset in policy_config.pass_door_offsets_m:
                if self._grid_free(center - offset * normal, z) and self._grid_free(center + offset * normal, z):
                    entry, exit_ = center - offset * normal, center + offset * normal
                    record["offset_m"] = offset
                    break
            record.update(center=np.round(center, 3).tolist(), normal=normal.tolist(), width_m=round(width, 3))
            through = float(np.dot(self._base_xy_yaw()[0] - center, normal))
            record["robot_along_normal_m"] = round(through, 3)
            if policy_config.pass_door_toward_pick and through >= policy_config.pass_door_through_m:
                record["skipped"] = "already_through"  # pushed the door and followed it into the pick room
                return False
            if entry is None:
                record["skipped"] = "entry_or_exit_not_free"
                return False
            if not self._keep_connected(entry, z):
                record["skipped"] = "entry_not_connected"
                return False
        except Exception as exc:  # plan straight to the object instead; recorded
            log.exception("[CHAIN] door pass setup failed")
            record["skipped"] = f"{type(exc).__name__}: {exc}"[:200]
            return False
        yaw = float(np.arctan2(normal[1], normal[0]))
        self._door_pass = dict(entry=entry, exit=exit_, yaw=yaw, aligned=False)
        self.nav_policy.reset()
        quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        self.nav_policy.goal_override = (np.array([entry[0], entry[1], z]), quat)
        self._door_pass["navigating"] = True
        self._enter(ChainStage.PASS_DOOR)
        return True

    def _door_pass_action(self):
        policy_config = self.config.policy_config
        state, record = self._door_pass, self.pick_result["door_pass"]
        xy, yaw = self._base_xy_yaw()
        if state["navigating"]:
            nav_action = self.nav_policy.get_action(None)
            if not nav_action.get("done", False):
                return nav_action
            state["navigating"] = False
            record["entry_nav_success"] = bool(nav_action.get("navigation_success", True))
            record["entry_error_m"] = round(float(np.linalg.norm(state["entry"] - xy)), 3)
            if record["entry_error_m"] > policy_config.pass_door_entry_max_error_m:
                record["skipped"] = "entry_not_reached"
                self._start_object_navigation()
                return self._object_navigation_action()
            self._stage_counter = 0
        target = state["exit"] if state["aligned"] else state["entry"]
        distance = float(np.linalg.norm(target - xy))
        yaw_error = abs(self._normalize_angle(state["yaw"] - yaw))
        if not state["aligned"] and distance <= 0.04 and yaw_error <= 0.05:
            state["aligned"] = True
            target, distance = state["exit"], float(np.linalg.norm(state["exit"] - xy))
        if (state["aligned"] and distance <= 0.06) or self._stage_counter >= policy_config.pass_door_max_steps:
            record.update(crossed=bool(state["aligned"] and distance <= 0.06), steps=self._stage_counter,
                          exit_error_m=round(float(np.linalg.norm(state["exit"] - xy)), 3))
            if not record["crossed"]:
                record["contacts"] = self._robot_contacts()
            self._start_object_navigation()
            return self._object_navigation_action()
        delta = target - xy
        if distance > policy_config.pass_door_step_m:
            delta = delta / distance * policy_config.pass_door_step_m
        dyaw = float(np.clip(self._normalize_angle(state["yaw"] - yaw), -policy_config.approach_step_rad,
                             policy_config.approach_step_rad))
        if yaw_error > policy_config.approach_turn_first_rad:
            delta = np.zeros(2)
        yaw_joint = float(np.asarray(self.robot_view.get_move_group("base").joint_pos, dtype=float)[2])
        self._stage_counter += 1
        return {"base": np.array([xy[0] + delta[0], xy[1] + delta[1], yaw_joint + dyaw])}

    def _block_door_leaf(self) -> None:
        """Mark the opened door leaf as non-navigable in the A* grid.

        LRL's A* grid comes from the static scene (door leaves are not in it), so after opening the
        door the second plan can run the base into the leaf (pilot 7055439, house 15: stuck for
        260 steps against the leaf). The leaf is the segment from the hinge through the handle to
        the far edge, widened by ``door_leaf_clearance_m`` (expert-only, simulator geometry).
        """
        policy_config = self.config.policy_config
        planner = self.nav_policy.nav_planner
        hinge = np.asarray(self.task.get_door_joint_position(), dtype=float).reshape(-1)[:3]
        handle = np.asarray(self.task.get_door_handle_position(), dtype=float).reshape(-1)[:3]
        direction = handle[:2] - hinge[:2]
        length = float(np.linalg.norm(direction))
        if length < 0.1:
            log.warning("[CHAIN] door leaf not blocked: handle %.3f m from hinge", length)
            return
        end = hinge[:2] + direction / length * (length + policy_config.door_leaf_extra_m)
        count = max(2, int(np.ceil(np.linalg.norm(end - hinge[:2]) / (planner.grid_spacing / 2))) + 1)
        points = np.linspace(hinge[:2], end, count)
        grid = planner.downscaled_grid.copy()
        radius = int(np.ceil(policy_config.door_leaf_clearance_m / planner.grid_spacing))
        rows, cols = np.ogrid[: grid.shape[0], : grid.shape[1]]
        blocked = 0
        for xy in points:
            r, c = planner.discretize_location(np.array([xy[0], xy[1], hinge[2]]))
            disk = (rows - r) ** 2 + (cols - c) ** 2 <= radius ** 2
            blocked += int(np.count_nonzero(grid & disk))
            grid[disk] = False
        planner._downscaled_grid = grid
        planner._dt = None  # distance transform and graph are rebuilt from the new grid
        planner._graph = None
        self.pick_result["door_leaf_cells_blocked"] = blocked
        self.pick_result["door_leaf_width_m"] = round(length + policy_config.door_leaf_extra_m, 3)

    def _start_object_navigation(self) -> None:
        task_config = self.config.task_config
        approach = np.asarray(self._approach_pose(), dtype=float)
        obj_position = np.asarray(task_config.pickup_obj_start_pose[:3], dtype=float)
        target = PickNavTarget(name=task_config.pickup_obj_name, position=obj_position)
        self.task.nav_objs = [[target] for _ in self.task.env.mj_datas]
        if self._attempt_start["pick"] is None:
            self._attempt_start["pick"] = int(self.task.num_steps_taken())
        self.nav_policy.reset()
        self._prepare_navigation_grid()
        z = float(self.robot_view.base.pose[2, 3])
        goal = self._object_navigation_goal(approach, z)
        if not self._keep_connected(goal, z):
            self.pick_result["goal_not_connected"] = True  # A* will report it; recorded for the summary
        goal = self._object_navigation_goal(approach, z)
        yaw = approach[2]
        quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        self.nav_policy.goal_override = (np.array([goal[0], goal[1], z]), quat)
        self._enter(ChainStage.NAVIGATE_OBJECT)
        if self._park_stage == "object" and not any(p["stage"] == "object" for p in self.park_errors):
            self._start_park_error("object", np.asarray(approach[:3], dtype=float), z)

    def _grid_connected(self, goal: np.ndarray, z: float) -> bool:
        """Robot cell (or the nearest free cell, as A* snaps to it) and goal cell in one free region."""
        from scipy import ndimage

        planner = self.nav_policy.nav_planner
        grid = planner.downscaled_grid
        labels, _ = ndimage.label(grid)
        _, nearest = ndimage.distance_transform_edt(~grid, return_indices=True)
        cells = []
        for xy in (self._base_xy_yaw()[0], goal):
            r, c = planner.discretize_location(np.array([xy[0], xy[1], z]))
            r, c = min(max(r, 0), grid.shape[0] - 1), min(max(c, 0), grid.shape[1] - 1)
            cells.append(labels[nearest[0][r, c], nearest[1][r, c]])
        return bool(cells[0] and cells[0] == cells[1])

    def _object_navigation_goal(self, approach: np.ndarray, z: float) -> np.ndarray:
        yaw = approach[2]
        # Drive to a point behind the approach pose on the line facing the object, turn there and
        # finish straight ahead: the arms stick out in front of the 0.35 m safety radius, and turning
        # next to furniture jammed them against it (pilot v3, house 3: 0.17 m / 0.62 rad short).
        goal = approach[:2]
        self.pick_result["pre_approach_offset_m"] = 0.0
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        policy_config = self.config.policy_config
        model, data = self.task.env.current_model, self.task.env.current_data
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
        for offset in policy_config.pre_approach_offsets_m:
            candidate = approach[:2] - offset * heading
            if not self._grid_free(candidate, z):
                continue
            clearance = static_clearance(model, data, self._static_geoms, candidate, z,
                                         policy_config.base_obstacle_top_m, policy_config.base_obstacle_min_height_m)
            if clearance >= policy_config.turn_clearance_m:
                goal = candidate
                self.pick_result["pre_approach_offset_m"] = float(offset)
                self.pick_result["pre_approach_clearance_m"] = round(clearance, 3)
                break
        return goal

    def _grid_free(self, xy: np.ndarray, z: float) -> bool:
        planner = self.nav_policy.nav_planner
        grid = planner.downscaled_grid  # True = free for the base centre (safety radius applied)
        r, c = planner.discretize_location(np.array([xy[0], xy[1], z]))
        return bool(0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c])

    def _approach_pose(self):
        """Sampled pick approach pose (x, y, yaw), or the shifted one of a pick retry."""
        if getattr(self, "_approach_override", None) is not None:
            return self._approach_override
        return getattr(self.config.task_config, "pick_approach_pose", None)

    def _approach_error(self) -> tuple[float, float]:
        approach = np.asarray(self._approach_pose(), dtype=float)
        xy, yaw = self._base_xy_yaw()
        return float(np.linalg.norm(approach[:2] - xy)), abs(self._normalize_angle(approach[2] - yaw))

    def _object_navigation_action(self):
        if self.stage == ChainStage.PARK_ERROR:
            return self._park_error_action()
        nav_action = self.nav_policy.get_action(None)
        if not nav_action.get("done", False):
            self._stage_counter += 1
            return nav_action
        nav_ok = bool(nav_action.get("navigation_success", True))
        distance, _ = self._approach_error()
        self.pick_result["navigation_succeeded"] = nav_ok
        self.pick_result["navigation_end_distance_m"] = distance
        if not nav_ok and distance > self.config.policy_config.nav_object_fallback_max_distance_m:
            return self._fail(ChainStage.NAVIGATE_OBJECT, "navigation_failed", approach_distance_m=distance)
        self._enter(ChainStage.APPROACH)
        return self._approach_action()

    def _approach_action(self):
        policy_config = self.config.policy_config
        distance, yaw_error = self._approach_error()
        self.approach_error = dict(distance_m=distance, yaw_rad=yaw_error)
        exact = distance <= policy_config.approach_tolerance_m and yaw_error <= policy_config.approach_tolerance_rad
        if exact or self._stage_counter >= policy_config.approach_max_steps:
            if not exact and (distance > policy_config.approach_relaxed_m or
                              yaw_error > policy_config.approach_relaxed_rad):
                return self._fail(ChainStage.APPROACH, "approach_not_reached", approach_distance_m=distance,
                                  approach_yaw_error=yaw_error)
            self._enter(ChainStage.PICK)
            return self.robot_view.get_noop_ctrl_dict()
        approach = np.asarray(self._approach_pose(), dtype=float)
        xy, yaw = self._base_xy_yaw()
        delta = approach[:2] - xy
        norm = float(np.linalg.norm(delta))
        if norm > policy_config.approach_step_m:
            delta = delta / norm * policy_config.approach_step_m
        dyaw = float(np.clip(self._normalize_angle(approach[2] - yaw), -policy_config.approach_step_rad,
                             policy_config.approach_step_rad))
        if yaw_error > policy_config.approach_turn_first_rad:
            delta = np.zeros(2)  # turn in place first, then drive straight to the approach pose
        # The base is position-controlled in joint space (holonomic x, y, yaw joints): keep the yaw
        # target continuous with the current joint value so the base never turns the long way round.
        yaw_joint = float(np.asarray(self.robot_view.get_move_group("base").joint_pos, dtype=float)[2])
        self._stage_counter += 1
        return {"base": np.array([xy[0] + delta[0], xy[1] + delta[1], yaw_joint + dyaw])}

    def _record_timeout(self, expert, label: str) -> None:
        """Before a step that will time out on a waypoint, record the joint error per move group.

        Pilot v3: waypoint timeouts were the most common expert failure (26, door and pick); cuRobo
        plans succeeded but execution stalled on the same waypoint at every replan. A waypoint
        covers base, torso and arm joints, so the error per group shows what is held back.
        """
        if expert is None:
            return
        trajectory = getattr(expert, "planned_trajectory", None)
        max_steps = getattr(expert.config.policy_config, "max_steps_per_waypoint", 100)
        if trajectory is None or expert.steps_spent_in_waypoint != max_steps - 1:
            return
        index = min(expert.trajectory_index, len(trajectory) - 1)
        waypoint = np.asarray(trajectory[index], dtype=float)
        current = np.asarray(expert._get_current_joint_positions(), dtype=float)
        errors = {group: round(float(np.max(np.abs(current[a:b] - waypoint[a:b]))), 4)
                  for group, (a, b) in expert.planner_joint_ranges.items() if b <= len(waypoint)}
        # Worst non-base joint against the simulator's joint range: v8-v11 had 0.6-1.2 rad arm errors with
        # no contact (cuRobo's URDF limits may allow angles the MuJoCo model does not).
        worst = None
        for group, (a, b) in expert.planner_joint_ranges.items():
            if group == "base" or b > len(waypoint):
                continue
            k = int(np.argmax(np.abs(current[a:b] - waypoint[a:b])))
            error = float(abs(current[a + k] - waypoint[a + k]))
            if worst is None or error > worst["error"]:
                worst = dict(group=group, joint=k, error=round(error, 4), current=round(float(current[a + k]), 4),
                             target=round(float(waypoint[a + k]), 4))
        if worst is not None:
            try:
                limits = np.asarray(self.robot_view.get_move_group(worst["group"]).joint_pos_limits, dtype=float)
                worst["sim_range"] = [round(float(v), 4) for v in limits[worst["joint"]]]
            except Exception as exc:
                worst["sim_range_error"] = f"{type(exc).__name__}"
        # Is the waypoint itself far from the previous one (a jump in the trajectory), or did the arm fall
        # behind a smooth trajectory? Pick-only l: 0.4-1.5 rad arm errors mid-trajectory with no contact.
        arm = np.ones(len(waypoint), dtype=bool)
        base = expert.planner_joint_ranges.get("base")
        if base is not None:
            arm[base[0]:base[1]] = False
        tracking = {}
        if index > 0:
            previous = np.asarray(trajectory[index - 1], dtype=float)
            tracking = dict(jump=round(float(np.max(np.abs(waypoint - previous)[arm])), 4),
                            from_previous=round(float(np.max(np.abs(current[: len(waypoint)] - previous)[arm])), 4))
        steps = np.abs(np.diff(np.asarray(trajectory, dtype=float), axis=0))[:, arm] if len(trajectory) > 1 else None
        if steps is not None and steps.size:
            tracking["largest_step"] = round(float(steps.max()), 4)
            tracking["largest_step_at"] = int(np.argmax(steps.max(1)) + 1)
        if len(self.waypoint_timeouts) < 40:
            self.waypoint_timeouts.append(dict(expert=label, phase=str(getattr(expert.get_phase(), "value", expert.get_phase())),
                                               waypoint=int(index), of=len(trajectory), max_abs_error=errors,
                                               worst_joint=worst, tracking=tracking,
                                               step=int(self.task.num_steps_taken()), contacts=self._robot_contacts()))

    def _robot_contacts(self, limit: int = 8) -> list[list]:
        """Robot body -> other body pairs in contact now, incl. robot self-contacts ("self")."""
        model, data = self.task.env.current_model, self.task.env.current_data
        pairs: dict[tuple[str, str], float] = {}
        for i in range(data.ncon):
            contact = data.contact[i]
            bodies = [model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2)]
            robot = [b.startswith("robot_0/") for b in bodies]
            if not robot[0] and not robot[1]:
                continue  # scene-only
            if robot[0] and robot[1]:
                # Self-contact (arm on torso, base, other arm): v11 had 0.65-1.76 rad arm errors with no
                # scene contact, and the URDF, MuJoCo joint and actuator ranges all match.
                key = (bodies[0].removeprefix("robot_0/"), bodies[1].removeprefix("robot_0/"), "self")
                pairs[key] = min(pairs.get(key, 0.0), float(contact.dist))
                continue
            mine, other = (bodies[0], bodies[1]) if robot[0] else (bodies[1], bodies[0])
            # The body itself, not its root: a door's root holds both the static frame and the leaf.
            body = model.body(other).id
            moving = False
            while body > 0 and not moving:
                moving = model.body_jntnum[body] > 0
                body = model.body_parentid[body]
            key = (mine.removeprefix("robot_0/"), other, "moving" if moving else "static")
            pairs[key] = min(pairs.get(key, 0.0), float(contact.dist))
        ranked = sorted(pairs.items(), key=lambda item: item[1])[:limit]
        return [[mine, other, kind, round(dist, 4)] for (mine, other, kind), dist in ranked]

    def _safe_record_timeout(self, expert, label: str) -> None:
        try:
            self._record_timeout(expert, label)
        except Exception as exc:  # diagnostics must not end the chain
            self.timeout_record_error = f"{type(exc).__name__}: {exc}"[:200]

    def _pick_action(self, observation):
        try:
            if self._pick_policy is None:
                self.pick_result["gpu_free_gb_before_pick"] = self._gpu_free_gb()
                pick_config = self.pick_config(self.config)
                self._pick_policy = pick_config.policy_config.policy_cls(pick_config, self.task)
                self._pick_policy.reset()  # pick data generation resets the expert after creating it
                self._set_waypoint_tolerance(self._pick_policy)
                self._install_pick_world(self._pick_policy)
                self._install_vertical_lift(self._pick_policy)
                self._install_straight_grasp(self._pick_policy)
                check_phase_names(self._pick_policy.get_all_phases(), PICK_PHASES, "pick")
            self._safe_record_timeout(self._pick_policy, "pick")
            self._install_pick_diagnostics(self._pick_policy)  # also without the local world (replans)
            action = self._pick_policy.get_action(observation)
        except Exception as exc:  # the expert's own failures end the chain; the record keeps the message
            message = str(exc)
            self.pick_result["error_type"] = type(exc).__name__
            self.pick_result["error_message"] = message[:300]
            if "out of memory" in message:
                self.pick_result["gpu_free_gb_at_error"] = self._gpu_free_gb()
                failure = "gpu_out_of_memory"
            elif "Max planning reattempts reached" in message:
                failure = "pick_planner_failed"
            elif "no planned trajectory" in message:
                failure = "pick_no_trajectory"
            else:
                log.exception("[CHAIN] pick expert error")
                failure = "pick_expert_error"
        else:
            failure = None
        if failure is not None:
            # Failed outside the except block: inside it the exception's traceback still holds the expert's
            # frames, so a retry (policy.retry_stages) could not free its cuRobo memory (~13 GB). The next pick
            # then ran out of GPU memory on 16-20 GB cards (retry pilot 7141354, 7 of 57 chains).
            return self._fail(ChainStage.PICK, failure)
        arm = getattr(self._pick_policy, "arm_side", None)
        close = self.config.policy_config.pick_gripper_close_command
        key = f"{arm}_gripper"
        if close is not None and arm and key in action:
            if float(np.asarray(action[key], dtype=float).ravel()[0]) > 0:
                action[key] = float(close)
        if arm and not action.get("done", False):
            value = action.get(key)
            value = None if value is None else float(np.asarray(value, dtype=float).ravel()[0])
            if value is not None and abs(value) >= 1.0:
                self._pick_gripper_command = action[key]
            elif self.config.policy_config.pick_persist_gripper and self._pick_gripper_command is not None:
                # On phase changes (PREGRASP -> GRASP -> LIFT -> DONE) the expert's phase step returns {} and
                # its get_action fills the gripper from the noop dict: -0.05 m "open" target, ~0 N on the RB-Y1
                # finger motor, so the grasped object loses its grip for that step (r house 3: robot contacts 0).
                action = {**action, key: self._pick_gripper_command}
                self.pick_result["gripper_filled"] = self.pick_result.get("gripper_filled", 0) + 1
            for group in (f"{arm}_arm", "torso"):
                if group in action:  # a real command, not the noop (current joint position)
                    target = np.asarray(action[group], dtype=float)
                    if not np.array_equal(target, self.robot_view.get_move_group(group).noop_ctrl):
                        self._pick_hold_targets[group] = target.copy()
        try:
            self._trace_grasp(self._pick_policy, action)
        except Exception as exc:  # diagnostics must not end the chain
            self.pick_result["grasp_trace_error"] = f"{type(exc).__name__}: {exc}"[:200]
        if action.get("done", False):
            hold_steps = int(self.config.policy_config.pick_hold_steps)
            if hold_steps > 0:
                hold = self.pick_result.setdefault("hold", [])
                if not hold:
                    self.pick_result["lifted_instant"] = bool(self.task.object_lifted())
                robot, other, _ = self._object_contact_counts()
                tcp_z = float(self.robot_view.get_move_group(f"{arm}_arm").leaf_frame_to_world[2, 3])
                hold.append([int(self.task.num_steps_taken()), self._object_rise(), robot, other, round(tcp_z, 4)])
                if len(hold) <= hold_steps:
                    return self._hold_action(arm)
                lifted = self._held(hold)
            else:
                lifted = bool(self.task.object_lifted())
            self.pick_result["lifted"] = lifted
            self.pick_result["arm"] = self._pick_policy.arm_side
            if not lifted:
                try:
                    self.pick_result["lift_state"] = self._lift_state()
                except Exception as exc:  # diagnostics must not end the chain differently
                    self.pick_result["lift_state_error"] = f"{type(exc).__name__}: {exc}"[:200]
                return self._fail(ChainStage.PICK, "object_not_lifted")
            self._enter(ChainStage.DONE)
            return self._done_action(chain_success=True)
        return action

    def _done_action(self, **metadata) -> dict:
        """LRL's done action (noop controls) with the gripper kept closed after a successful pick.

        Chain l: three chains lifted the object (hold test passed, task success True on every hold step),
        then the done step's noop gripper (0 N) let go and the episode's final judge_success read False.
        The arm comes from _pick_arm_side: _enter(DONE) releases the pick expert before this is called
        (chain m house 3: the first version of this fix read _pick_policy, found None, sent the noop).
        """
        action = super()._done_action(**metadata)
        policy = getattr(self, "_pick_policy", None)
        arm = getattr(policy, "arm_side", None) or getattr(self, "_pick_arm_side", None)
        if arm is not None and (getattr(self, "pick_result", None) or {}).get("lifted"):
            action.update(self._hold_action(arm))
        return action

    def _hold_action(self, arm: str) -> dict:
        """Keep the arm where it is and the gripper closed (the noop gripper command is 0 N)."""
        action = self.robot_view.get_noop_ctrl_dict()
        close = self.config.policy_config.pick_gripper_close_command
        action[f"{arm}_gripper"] = np.array([100.0 if close is None else float(close)])
        if self.config.policy_config.pick_hold_latch_arm:
            action.update({group: target.copy() for group, target in self._pick_hold_targets.items()})
        return action

    def _held(self, hold: list) -> bool:
        """Lift test over the hold window (policy.pick_hold_steps) instead of one instant.

        Pick-only o: lifted objects (5-7 cm up, gripper on them) failed MolmoSpaces' instant test because
        the grasped object chatters and its robot contacts drop to 0 on single steps. Here: risen at
        every step, touching nothing but the robot at every step, robot contact on at least half.
        """
        threshold = float(self.config.task_config.succ_pos_threshold)
        rises = [row[1] for row in hold]
        robot = [row[2] > 0 for row in hold]
        other = [row[3] > 0 for row in hold]
        return min(rises) >= threshold and not any(other) and 2 * sum(robot) >= len(robot)

    # ---- perturbed chains: parking error, then the expert's recovery ------------------------------
    def _choose_park_error_stage(self) -> str | None:
        """policy.park_error_stages: one applicable stage per chain, chosen from the task (deterministic)."""
        import zlib
        stages = [s for s in self.config.policy_config.park_error_stages
                  if s == "object" or (s == "door" and self.task.uses_door)]
        if not stages:
            return None
        self._park_rng = np.random.default_rng(zlib.crc32(repr(self._park_key()).encode()))
        return stages[int(self._park_rng.integers(len(stages)))]

    def _park_key(self):
        task_config = self.config.task_config
        return (str(self.task.env.current_model_path), task_config.door_body_name, task_config.pickup_obj_name,
                tuple(np.round(np.asarray(task_config.pick_approach_pose, dtype=float), 3)))

    def _door_parking_pose(self) -> np.ndarray | None:
        """Where LRL's door navigation stops: the last row (x, y, yaw) of its plan, the point on the A* path
        path_min_dist_to_target_center from the door, facing it (turn guard applied).

        Not target_pos_quat: that is only the free boundary point sampled next to the door, which A* never
        reaches (stop_plan cuts the path earlier). Smoke 7130449: in house 1185 it lay on the wall line beside
        the doorway, so every wrong pose behind it was inside the wall; both door chains skipped the error.
        """
        plan = self.nav_policy.nav_plan
        if plan is None or len(plan) == 0:
            return None
        return np.asarray(plan[-1], dtype=float).reshape(-1)[:3]

    def _start_park_error(self, stage: str, reference: np.ndarray, z: float) -> bool:
        """Drive to a wrong pose near `reference` (x, y, yaw) first. False (recorded) if none is free and reachable."""
        cfg = self.config.policy_config
        rng = self._park_rng
        forward = float(rng.uniform(*cfg.park_error_forward_m))
        lateral = float(rng.uniform(*cfg.park_error_lateral_m))
        yaw = float(rng.uniform(*cfg.park_error_yaw_rad))
        signs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        first = int(rng.integers(4))
        c, s = np.cos(reference[2]), np.sin(reference[2])
        record = dict(stage=stage, reference=[round(float(v), 3) for v in reference],
                      start_step=int(self.task.num_steps_taken()))
        if stage == "object":
            self._prepare_navigation_grid()
        for scale in (1.0, 0.85, 0.7):
            for side, turn in signs[first:] + signs[:first]:
                f, l, w = forward * scale, side * lateral * scale, turn * yaw
                goal = reference + np.array([c * f - s * l, s * f + c * l, w])
                if not self._grid_free(goal[:2], z) or not self._grid_connected(goal[:2], z):
                    continue
                quat = np.array([np.cos(goal[2] / 2), 0.0, 0.0, np.sin(goal[2] / 2)])
                self.nav_policy.reset()
                self.nav_policy.goal_override = (np.array([goal[0], goal[1], z]), quat)
                record.update(offset=[round(f, 3), round(l, 3), round(w, 3)],
                              goal=[round(float(v), 3) for v in goal], hold=0)
                self._park = dict(record=record, phase="drive", steps=0, hold=0, goal=goal)
                self.park_errors.append(record)
                self._enter(ChainStage.PARK_ERROR)
                return True
        record["skipped"] = "no free reachable wrong pose"
        self.park_errors.append(record)
        return False

    def _park_error_action(self):
        cfg = self.config.policy_config
        park = self._park
        if park["phase"] == "drive":
            nav_action = self.nav_policy.get_action(None)
            park["steps"] += 1
            if not nav_action.get("done", False) and park["steps"] < cfg.park_error_max_steps:
                return nav_action
            xy, yaw = self._base_xy_yaw()
            park["record"].update(reached_step=int(self.task.num_steps_taken()),
                                  navigation_success=bool(nav_action.get("navigation_success", False)),
                                  end_error_to_goal_m=round(float(np.linalg.norm(park["goal"][:2] - xy)), 3))
            # LRL's plan ends facing the navigation target, not the goal yaw (smoke 7130449: 3 of 4 wrong
            # poses 0.7-0.9 rad off the sampled yaw): turn in place to it where the base has room.
            park["phase"], park["turn"] = "turn", 0
            if self.nav_policy.turn_clearance is not None:
                clearance = float(self.nav_policy.turn_clearance(xy))
                park["record"]["turn_clearance_m"] = round(clearance, 3)
                if clearance < self.nav_policy.turn_clearance_m:
                    park["phase"] = "settled"
        if park["phase"] == "turn":
            xy, yaw = self._base_xy_yaw()
            error = self._normalize_angle(park["goal"][2] - yaw)
            if abs(error) > cfg.park_error_turn_tolerance_rad and park["turn"] < cfg.park_error_turn_max_steps:
                park["turn"] += 1
                # Same command as the approach: keep the yaw joint target continuous with its current value.
                yaw_joint = float(np.asarray(self.robot_view.get_move_group("base").joint_pos, dtype=float)[2])
                step = float(np.clip(error, -cfg.approach_step_rad, cfg.approach_step_rad))
                return {"base": np.array([xy[0], xy[1], yaw_joint + step])}
            park["phase"] = "settled"
        if park["phase"] == "settled":
            xy, yaw = self._base_xy_yaw()
            reference = np.asarray(park["record"]["reference"], dtype=float)
            park["record"].update(turn_steps=park["turn"],
                                  end_offset_from_reference_m=round(float(np.linalg.norm(reference[:2] - xy)), 3),
                                  end_yaw_offset_rad=round(float(self._normalize_angle(yaw - reference[2])), 3))
            park["phase"] = "hold"
        if park["hold"] < cfg.park_error_hold_steps:
            park["hold"] += 1
            park["record"]["hold"] = park["hold"]
            return self.robot_view.get_noop_ctrl_dict()
        # Recovery: the expert re-plans from the wrong pose to the real one.
        park["record"]["end_step"] = int(self.task.num_steps_taken())
        stage = park["record"]["stage"]
        self._park = None
        self.nav_policy.goal_override = None
        self.nav_policy.reset()
        if stage == "door":
            self.current_phase = NavThenDoorOpeningPhase.NAVIGATE
            self._enter(ChainStage.NAVIGATE_DOOR)
            return self.robot_view.get_noop_ctrl_dict()
        self._start_object_navigation()
        return self._object_navigation_action()

    def _start_nav_pick(self):
        """navigate>pick (task.NAV_PICK_TEMPLATE): no door stage; the arms start at ARM_HOME (RB-Y1 init
        pose, where the door template's retract leaves them), so the chain goes straight to the object."""
        self.door_result = dict(skipped=True)
        self._start_object_navigation()
        return self._object_navigation_action()

    def _start_pick_only(self):
        """Diagnostic mode (policy.pick_only): the base starts at the sampled approach pose, only the pick runs.

        Every chain that reached the pick in v10/v11 failed there, after 300-600 steps of door and
        navigation. Same sampled tasks, same pick code, minutes per trial instead of a whole chain.
        """
        approach = np.asarray(self.config.task_config.pick_approach_pose, dtype=float)
        pose = np.eye(4)
        pose[:3, 3] = [approach[0], approach[1], float(self.robot_view.base.pose[2, 3])]
        pose[:2, :2] = [[np.cos(approach[2]), -np.sin(approach[2])], [np.sin(approach[2]), np.cos(approach[2])]]
        self.robot_view.base.pose = pose
        model, data = self.task.env.current_model, self.task.env.current_data
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        self.pick_result["pick_only"] = True
        self.pick_result["start_contacts"] = self._robot_contacts()
        self._enter(ChainStage.PICK)
        return self.robot_view.get_noop_ctrl_dict()

    # ---- natural-failure recovery (policy.retry_stages) -----------------------------------------------
    @staticmethod
    def _attempt_kind(stage: ChainStage) -> str | None:
        if stage in (ChainStage.NAVIGATE_DOOR, ChainStage.FINAL_ALIGN, ChainStage.DOOR_OPENING):
            return "door"
        if stage in (ChainStage.NAVIGATE_OBJECT, ChainStage.APPROACH, ChainStage.PICK):
            return "pick"
        return None

    def _retry_kind(self, stage: ChainStage, reason: str) -> str | None:
        """"door" or "pick" if this failure is retried (policy.retry_stages), else None."""
        cfg = self.config.policy_config
        kind = self._attempt_kind(stage)
        if not cfg.retry_stages or kind not in cfg.retry_stages:
            return None
        if reason not in (cfg.retry_door_reasons if kind == "door" else cfg.retry_pick_reasons):
            return None
        if sum(a.get("kind") == kind and a.get("retried") for a in self.attempts) >= cfg.retry_max:
            return None
        if kind == "pick" and self._object_fell():
            return None
        return kind

    def _object_fell(self) -> bool:
        try:
            return self._object_rise() < -self.config.policy_config.retry_object_drop_m
        except Exception:  # no target object (door-only setups): nothing to drop
            return False

    def _attempt_record(self, kind: str, stage: ChainStage, reason: str, metadata: dict, retried: bool) -> dict:
        xy, yaw = self._base_xy_yaw()
        attempt = dict(kind=kind, index=1 + sum(a.get("kind") == kind for a in self.attempts),
                       start_step=self._attempt_start.get(kind) or 0, fail_step=int(self.task.num_steps_taken()),
                       stage=stage.value, reason=reason, retried=retried,
                       base_xy_yaw=[round(float(xy[0]), 3), round(float(xy[1]), 3), round(float(yaw), 3)])
        attempt.update({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                        for k, v in metadata.items() if v is None or np.isscalar(v)})
        try:
            attempt["contacts"] = self._robot_contacts()
        except Exception as exc:  # diagnostics only
            attempt["contacts_error"] = f"{type(exc).__name__}: {exc}"[:200]
        if kind == "door":
            attempt["door_result"] = dict(self.door_result)
            try:
                attempt["open_fraction"] = round(float(self.task.get_door_open_percentage()), 3)
            except Exception:
                pass
        else:
            attempt["approach_pose"] = [round(float(v), 3) for v in np.asarray(self._approach_pose(), dtype=float)]
            try:
                attempt["object_rise_m"] = self._object_rise()
            except Exception:
                pass
            if retried:  # the next attempt records its own; the last attempt's stay in pick_result
                attempt["pick_result"] = {k: self.pick_result.pop(k) for k in PICK_ATTEMPT_KEYS if k in self.pick_result}
        self.attempts.append(attempt)
        return attempt

    def _start_recover(self, kind: str, stage: ChainStage, reason: str, metadata: dict):
        """A failed door or pick attempt: let go, home the arms, back off, then try again (_restart_attempt)."""
        log.warning("[CHAIN] %s attempt failed in %s: %s; recovering for a retry", kind, stage.value, reason)
        attempt = self._attempt_record(kind, stage, reason, metadata, retried=True)
        if kind == "door":
            if self._door_reference is None:  # the first door navigation's end, before the planner is reset
                self._door_reference = self._door_parking_pose()
        else:
            if self._pick_policy is not None:
                self._pick_arm_side = getattr(self._pick_policy, "arm_side", None)
            self._pick_policy = None
            self._pick_gripper_command = None
            self._pick_hold_targets = {}
        self._release_experts()  # drops the door expert; the pick expert was dropped above
        self._recover = dict(kind=kind, phase="release", steps=0, counter=0, attempt=attempt)
        self._enter(ChainStage.RECOVER)
        return self._recover_action()

    def _open_grippers(self, action: dict) -> dict:
        for side in ("left", "right"):
            action[f"{side}_gripper"] = -100.0  # open, as the cuRobo experts command it
        return action

    def _recover_action(self):
        cfg = self.config.policy_config
        rec = self._recover
        rec["steps"] += 1
        if rec["phase"] == "release":  # let go of the handle or object first, arms where they are
            if rec["steps"] <= cfg.recover_release_steps:
                return self._open_grippers(self.robot_view.get_noop_ctrl_dict())
            rec["phase"] = "retract"
        if rec["phase"] == "retract":
            action, error = self._arm_home_step()
            if error > cfg.retract_tolerance_rad and rec["counter"] < cfg.retract_max_steps:
                rec["counter"] += 1
                return action
            rec["attempt"]["recover_arm_error_rad"] = round(error, 3)
            xy, yaw = self._base_xy_yaw()
            rec.update(phase="back", origin=np.asarray(xy, dtype=float).copy(), yaw=float(yaw), moved=0.0)
        if rec["phase"] == "back":
            action = self._back_step(rec)
            if action is not None:
                return action
        return self._restart_attempt(rec)

    def _back_step(self, rec: dict) -> dict | None:
        """Straight back (heading kept) up to recover_back_m; None when done or the next step nears static geometry."""
        cfg = self.config.policy_config
        remaining = cfg.recover_back_m - rec["moved"]
        if remaining <= 1e-6:
            return None
        heading = np.array([np.cos(rec["yaw"]), np.sin(rec["yaw"])])
        step = min(cfg.recover_back_step_m, remaining)
        here = rec["origin"] - rec["moved"] * heading
        target = rec["origin"] - (rec["moved"] + step) * heading
        now, after = self._static_clearance_at(here), self._static_clearance_at(target)
        if after < min(now, cfg.recover_back_clearance_m) - 1e-3:
            rec["attempt"]["recover_back_blocked"] = dict(clearance_m=round(now, 3), next_m=round(after, 3))
            return None
        rec["moved"] += step
        rec["attempt"]["recover_back_m"] = round(rec["moved"], 3)
        action = self._open_grippers(self.robot_view.get_noop_ctrl_dict())
        # Same command as the approach: x, y targets in the world, yaw target continuous with the joint value.
        yaw_joint = float(np.asarray(self.robot_view.get_move_group("base").joint_pos, dtype=float)[2])
        action["base"] = np.array([target[0], target[1], yaw_joint])
        return action

    def _static_clearance_at(self, xy) -> float:
        cfg = self.config.policy_config
        model, data = self.task.env.current_model, self.task.env.current_data
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
        return static_clearance(model, data, self._static_geoms, xy, float(self.robot_view.base.pose[2, 3]),
                                cfg.base_obstacle_top_m, cfg.base_obstacle_min_height_m)

    def _restart_attempt(self, rec: dict):
        kind, attempt = rec["kind"], rec["attempt"]
        step = int(self.task.num_steps_taken())
        attempt["recover_end_step"] = step
        self._recover = None
        self._attempt_start[kind] = step
        if kind == "door":
            goal = self._door_retry_goal(attempt)
            self._cap_base["door"] = self.stage_steps.get(ChainStage.DOOR_OPENING.value, 0)
            # LRL's composite policy from its start: navigate (to the shifted pose), align, a new door expert.
            self.current_phase = NavThenDoorOpeningPhase.NAVIGATE
            self.navigation_succeeded = None
            self.final_align_steps = 0
            self._opening_policy = None
            self.nav_policy.reset()
            self.nav_policy.goal_override = goal
            self._enter(ChainStage.NAVIGATE_DOOR)
            return self.robot_view.get_noop_ctrl_dict()
        if self._object_fell():  # released it and it fell off its support: nothing left to retry
            return self._fail(ChainStage.PICK, "object_fell_after_release")
        self._cap_base["pick"] = self.stage_steps.get(ChainStage.PICK.value, 0)
        self._approach_override = self._pick_retry_pose(attempt)
        self._release_experts()  # again, now that nothing from the failed attempt is held: GPU memory back
        self._start_object_navigation()
        return self._object_navigation_action()

    def _used_retry_shifts(self, kind: str, key: str) -> list:
        """Shifts earlier retries of this kind already used: a retry never repeats a failed pose."""
        return [a["retry_goal"].get(key) for a in self.attempts
                if a.get("kind") == kind and isinstance(a.get("retry_goal"), dict)]

    def _door_retry_goal(self, attempt: dict):
        """Shifted parking pose for door retry k (policy.retry_door_offsets_m), facing the handle; None = LRL's plan."""
        cfg = self.config.policy_config
        reference, offsets = self._door_reference, cfg.retry_door_offsets_m
        if reference is None or not offsets:
            attempt["retry_goal"] = "lrl_plan"
            return None
        z = float(self.robot_view.base.pose[2, 3])
        handle = self._handle_position()
        far = None if handle is None else float(np.linalg.norm(np.asarray(handle)[:2] - reference[:2]))
        if far is not None and far > cfg.handoff_after_nav_failure_max_distance_to_handle_m:
            # The first navigation stopped where no handoff is possible (retry check: 3.4 m from the handle,
            # final align timed out): shifts around that spot do not help, LRL plans again from scratch.
            attempt["retry_goal"] = dict(pose="lrl_plan", reference_to_handle_m=round(far, 3))
            return None
        c, s = np.cos(reference[2]), np.sin(reference[2])
        first = (attempt["index"] - 1) % len(offsets)
        used = self._used_retry_shifts("door", "offset_m")
        for j in range(len(offsets)):
            forward, lateral = (float(v) for v in offsets[(first + j) % len(offsets)])
            if [forward, lateral] in used:
                continue
            xy = reference[:2] + np.array([c * forward - s * lateral, s * forward + c * lateral])
            if not self._grid_free(xy, z) or not self._grid_connected(xy, z):
                continue
            yaw = float(reference[2]) if handle is None else float(np.arctan2(handle[1] - xy[1], handle[0] - xy[0]))
            attempt["retry_goal"] = dict(offset_m=[forward, lateral],
                                         pose=[round(float(xy[0]), 3), round(float(xy[1]), 3), round(yaw, 3)])
            return np.array([xy[0], xy[1], z]), np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        attempt["retry_goal"] = "lrl_plan (no free shifted pose)"
        return None

    def _pick_retry_pose(self, attempt: dict) -> np.ndarray | None:
        """Approach pose for pick retry k: the sampled one shifted sideways or back (policy.retry_pick_shifts_m),
        facing the object or with the sampled heading, kept only if it passes the sampler's checks (base box
        clear of static geometry, room to turn at the pre-approach point, connected). None = the sampled pose."""
        cfg = self.config.policy_config
        task_config = self.config.task_config
        sampled = np.asarray(task_config.pick_approach_pose, dtype=float)
        shifts = cfg.retry_pick_shifts_m
        if not shifts:
            attempt["retry_goal"] = "sampled"
            return None
        env = self.task.env
        obj = env.object_managers[env.current_batch_index].get_object_by_name(task_config.pickup_obj_name)
        target = np.asarray(obj.position, dtype=float)[:2]
        z = float(self.robot_view.base.pose[2, 3])
        model, data = env.current_model, env.current_data
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
        self._prepare_navigation_grid()
        margin = float(getattr(self.config.task_sampler_config, "pick_approach_base_margin_m", 0.03))
        forward = np.array([np.cos(sampled[2]), np.sin(sampled[2])])
        left = np.array([-forward[1], forward[0]])
        first = (attempt["index"] - 1) % len(shifts)
        used = self._used_retry_shifts("pick", "shift_m")
        tried = []
        for j in range(len(shifts)):
            lateral, back = (float(v) for v in shifts[(first + j) % len(shifts)])
            if [lateral, back] in used:
                continue
            xy = sampled[:2] + lateral * left - back * forward
            facing = float(np.arctan2(target[1] - xy[1], target[0] - xy[0]))
            for yaw in (facing, float(sampled[2])):
                pose = np.eye(4)
                pose[:3, 3] = [xy[0], xy[1], z]
                pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
                _, stats = base_slab_cuboids(model, data, pose, self._static_geoms, cfg.base_obstacle_radius_m,
                                             cfg.base_obstacle_top_m, cfg.base_obstacle_min_height_m, 0,
                                             margin=margin, from_floor=cfg.pick_base_obstacle_from_floor)
                if stats["dropped_overlap"]:
                    tried.append([lateral, back, round(yaw, 3), "base_overlap"])
                    continue
                approach = np.array([xy[0], xy[1], yaw])
                offset, _ = turn_point_offset(model, data, self._static_geoms, approach, z, cfg.pre_approach_offsets_m,
                                              cfg)
                if offset is None:
                    tried.append([lateral, back, round(yaw, 3), "no_turn_room"])
                    continue
                pre = xy - offset * np.array([np.cos(yaw), np.sin(yaw)])
                if not self._grid_free(pre, z) or not self._grid_connected(pre, z):
                    tried.append([lateral, back, round(yaw, 3), "not_connected"])
                    continue
                attempt["retry_goal"] = dict(shift_m=[lateral, back], pose=[round(float(v), 3) for v in approach],
                                             facing=yaw == facing, tried=tried)
                return approach
        attempt["retry_goal"] = dict(pose="sampled", tried=tried)
        return None

    # ---- main ---------------------------------------------------------------------------
    def get_action(self, observation):
        action = self._stage_action(observation)
        if self.config.policy_config.torso_hold_zero and isinstance(action, dict):
            # Both experts' cuRobo models lock torso_0..5 at 0 (rby1m_*_arm_holobase.yml), but the noop
            # dicts (LRL handoffs, retract, done) command the torso to wherever it is, so a sway while
            # driving became the held target (chain m house 20: torso_0 0.09 rad, gripper 6 cm below
            # the planned door-knob grasp, ten misses until the door cap).
            action["torso"] = np.zeros(len(self.robot_view.get_move_group("torso").joint_pos))
        return action

    def _stage_action(self, observation):
        self._count()
        if self.config.policy_config.pick_only and self.stage == ChainStage.NAVIGATE_DOOR:
            return self._start_pick_only()
        if self.stage == ChainStage.NAVIGATE_DOOR and not self.task.uses_door:
            return self._start_nav_pick()
        if self.stage == ChainStage.PARK_ERROR:
            return self._park_error_action()
        if (self.stage == ChainStage.NAVIGATE_DOOR and self._park_stage == "door" and not self.park_errors
                and self.current_phase == NavThenDoorOpeningPhase.NAVIGATE):
            reference = self._door_parking_pose()
            if reference is None:
                self.park_errors.append(dict(stage="door", start_step=int(self.task.num_steps_taken()),
                                             skipped="no door navigation plan"))
            elif self._start_park_error("door", reference, float(self.robot_view.base.pose[2, 3])):
                return self._park_error_action()
        if self.stage in (ChainStage.NAVIGATE_DOOR, ChainStage.FINAL_ALIGN, ChainStage.DOOR_OPENING):
            door_steps = self.stage_steps.get(ChainStage.DOOR_OPENING.value, 0) - self._cap_base["door"]
            if door_steps > self.config.policy_config.door_max_steps:
                # The door expert can loop in recovery until the horizon (2382 steps in pilot 7055439);
                # successful door stages there took at most 463 steps.
                if self.config.policy_config.door_cap_accept_open and self.task.door_open_now():
                    # policy.door_cap_accept_open: the door passes the task's own open test (r h1 t2: 0.79
                    # open at the cap, the expert still pulling towards fully open) -> end the door stage
                    # as a finished one; retract opens the grippers.
                    return self._after_door({"door_cap": True})
                self.door_result = dict(opened=bool(self.task.door_open_now()),
                                        open_fraction=float(self.task.get_door_open_percentage()),
                                        navigation_succeeded=self.navigation_succeeded)
                return self._fail(ChainStage.DOOR_OPENING, "door_timeout")
            if self.current_phase == NavThenDoorOpeningPhase.DOOR_OPENING:
                self._safe_record_timeout(self._opening_policy, "door")
            action = super().get_action(observation)
            if self._opening_policy is not None and not self._door_phases_checked:
                check_phase_names(self._opening_policy.get_all_phases(), DOOR_PHASES, "door")
                self._door_phases_checked = True
            if self.current_phase == NavThenDoorOpeningPhase.DONE:
                return self._after_door(action)
            stage = self._door_stage()
            if stage != self.stage:
                self.stage_log.append([stage.value, int(self.task.num_steps_taken())])
            self.stage = stage
            return action
        if self.stage == ChainStage.RETRACT:
            return self._retract_action()
        if self.stage == ChainStage.RECOVER:
            return self._recover_action()
        if self.stage == ChainStage.PASS_DOOR:
            try:
                return self._door_pass_action()
            except Exception as exc:  # new stage (v11): fall back to planning to the object; recorded
                log.exception("[CHAIN] door pass failed")
                self.pick_result.setdefault("door_pass", {})["error"] = f"{type(exc).__name__}: {exc}"[:300]
                self._start_object_navigation()
                return self._object_navigation_action()
        if self.stage == ChainStage.NAVIGATE_OBJECT:
            return self._object_navigation_action()
        if self.stage == ChainStage.APPROACH:
            return self._approach_action()
        if self.stage == ChainStage.PICK:
            pick_steps = self.stage_steps.get(ChainStage.PICK.value, 0) - self._cap_base["pick"]
            if pick_steps > self.config.policy_config.pick_max_steps:
                return self._fail(ChainStage.PICK, "pick_timeout")
            return self._pick_action(observation)
        return self._done_action()
