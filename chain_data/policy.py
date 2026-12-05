"""Chain expert: LRL's navigate -> open door, then retract -> navigate -> approach -> pick.

The door part is LRL's ``NavThenDoorOpeningPolicy`` unchanged. After it finishes, the
door is checked (openness threshold of the door task); then the arms return to the
initial pose, A* (LRL's planner) drives to the pick approach pose chosen by the sampler,
a short straight approach removes the planner's grid error, and MolmoSpaces' cuRobo pick
expert (the one behind MolmoBot's pick data) runs from there.

Phase ids written per step (policy_phase): top-level stages 0-7, door sub-phases
100 + DoorOpeningPhase, pick sub-phases 200 + PickAndPlacePhase index.
"""
from dataclasses import dataclass
from enum import Enum
import gc
import logging
from typing import Any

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


class ChainStage(str, Enum):
    NAVIGATE_DOOR = "navigate_door"
    FINAL_ALIGN = "final_align"
    DOOR_OPENING = "door_opening"
    RETRACT = "retract"
    NAVIGATE_OBJECT = "navigate_object"
    APPROACH = "approach"
    PICK = "pick"
    DONE = "done"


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


class ChainPolicy(NavThenDoorOpeningPolicy):
    @staticmethod
    def pick_config(config):
        return config.model_copy(deep=True, update={"policy_config": config.policy_config.pick_policy_config,
                                                    "task_type": "pick"})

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
        self._set_waypoint_tolerance(policy)
        return policy

    def _set_waypoint_tolerance(self, expert) -> None:
        """Per-group "waypoint reached" tolerance for the cuRobo experts (theirs: 0.0275 on every joint).

        Pilot v4 waypoint timeouts: the arm tracked exactly but the position-controlled holonomic base
        stayed 2.9-3.7 cm behind base waypoints (pick pregrasp, door), and while pulling a door
        (randomised stiffness and damping) the arm stayed 0.029-0.038 rad behind. Each timeout
        replanned the same motion from scratch until the expert gave up.
        """
        policy_config = self.config.policy_config
        base_tol, arm_tol = policy_config.waypoint_tolerance_base, policy_config.waypoint_tolerance_joint
        if base_tol is None or getattr(expert, "_chain_waypoint_tolerance", False):
            return

        def reached(waypoint, tolerance=None):
            current = np.asarray(expert._get_current_joint_positions(), dtype=float)
            waypoint = np.asarray(waypoint, dtype=float)
            limits = np.full(len(waypoint), arm_tol)
            base = expert.planner_joint_ranges.get("base")
            if base is not None:
                limits[base[0]:base[1]] = base_tol
            return bool(np.all(np.abs(current[: len(waypoint)] - waypoint) < limits))

        expert._is_waypoint_reached = reached
        expert._chain_waypoint_tolerance = True

    def _init_chain_state(self) -> None:
        self.stage = ChainStage.NAVIGATE_DOOR
        self._pick_policy = None
        self.stage_steps: dict[str, int] = {}
        self.stage_entry_step: dict[str, int] = {}
        self.failure_stage: str | None = None
        self.failure_reason: str | None = None
        self.door_result: dict[str, Any] = {}
        self.pick_result: dict[str, Any] = {}
        self.approach_error: dict[str, float] = {}
        self.waypoint_timeouts: list[dict[str, Any]] = []
        self.timeout_record_error: str | None = None
        self._stage_counter = 0
        self._door_phases_checked = False
        self.nav_policy.goal_override = None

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
                    door_result=self.door_result, pick_result=self.pick_result,
                    approach_error=self.approach_error, waypoint_timeouts=self.waypoint_timeouts,
                    timeout_record_error=self.timeout_record_error)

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
        log.warning("[CHAIN] failed in %s: %s", stage.value, reason)
        self.failure_stage, self.failure_reason = stage.value, reason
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

    def _retract_action(self):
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
        if error <= policy_config.retract_tolerance_rad or self._stage_counter >= policy_config.retract_max_steps:
            if error > policy_config.retract_tolerance_rad:
                log.warning("[CHAIN] retract timed out with %.3f rad left; continuing", error)
            self._start_object_navigation()
            return self._object_navigation_action()
        self._stage_counter += 1
        return action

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
        approach = np.asarray(task_config.pick_approach_pose, dtype=float)
        obj_position = np.asarray(task_config.pickup_obj_start_pose[:3], dtype=float)
        target = PickNavTarget(name=task_config.pickup_obj_name, position=obj_position)
        self.task.nav_objs = [[target] for _ in self.task.env.mj_datas]
        self.nav_policy.reset()
        if self.config.policy_config.block_door_leaf:
            try:
                self._block_door_leaf()
            except Exception as exc:  # navigate without the leaf rather than lose the chain; recorded
                log.exception("[CHAIN] could not block the door leaf")
                self.pick_result["door_leaf_error"] = f"{type(exc).__name__}: {exc}"[:300]
        z = float(self.robot_view.base.pose[2, 3])
        yaw = approach[2]
        # Drive to a point behind the approach pose on the line facing the object, turn there and
        # finish straight ahead: the arms stick out in front of the 0.35 m safety radius, and turning
        # next to furniture jammed them against it (pilot v3, house 3: 0.17 m / 0.62 rad short).
        goal = approach[:2]
        self.pick_result["pre_approach_offset_m"] = 0.0
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        for offset in self.config.policy_config.pre_approach_offsets_m:
            candidate = approach[:2] - offset * heading
            if self._grid_free(candidate, z):
                goal = candidate
                self.pick_result["pre_approach_offset_m"] = float(offset)
                break
        quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        self.nav_policy.goal_override = (np.array([goal[0], goal[1], z]), quat)
        self._enter(ChainStage.NAVIGATE_OBJECT)

    def _grid_free(self, xy: np.ndarray, z: float) -> bool:
        planner = self.nav_policy.nav_planner
        grid = planner.downscaled_grid  # True = free for the base centre (safety radius applied)
        r, c = planner.discretize_location(np.array([xy[0], xy[1], z]))
        return bool(0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c])

    def _approach_error(self) -> tuple[float, float]:
        approach = np.asarray(self.config.task_config.pick_approach_pose, dtype=float)
        xy, yaw = self._base_xy_yaw()
        return float(np.linalg.norm(approach[:2] - xy)), abs(self._normalize_angle(approach[2] - yaw))

    def _object_navigation_action(self):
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
        approach = np.asarray(self.config.task_config.pick_approach_pose, dtype=float)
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
        if len(self.waypoint_timeouts) < 40:
            self.waypoint_timeouts.append(dict(expert=label, phase=str(getattr(expert.get_phase(), "value", expert.get_phase())),
                                               waypoint=int(index), of=len(trajectory), max_abs_error=errors,
                                               step=int(self.task.num_steps_taken()), contacts=self._robot_contacts()))

    def _robot_contacts(self, limit: int = 8) -> list[list]:
        """Robot body -> other body pairs in contact now (pilot v5/v6: what holds the base back)."""
        model, data = self.task.env.current_model, self.task.env.current_data
        pairs: dict[tuple[str, str], float] = {}
        for i in range(data.ncon):
            contact = data.contact[i]
            bodies = [model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2)]
            robot = [b.startswith("robot_0/") for b in bodies]
            if robot[0] == robot[1]:
                continue  # self-contact or scene-only
            mine, other = (bodies[0], bodies[1]) if robot[0] else (bodies[1], bodies[0])
            root = model.body(model.body_rootid[model.body(other).id]).name
            key = (mine.removeprefix("robot_0/"), root)
            pairs[key] = min(pairs.get(key, 0.0), float(contact.dist))
        ranked = sorted(pairs.items(), key=lambda item: item[1])[:limit]
        return [[mine, other, round(dist, 4)] for (mine, other), dist in ranked]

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
                check_phase_names(self._pick_policy.get_all_phases(), PICK_PHASES, "pick")
            self._safe_record_timeout(self._pick_policy, "pick")
            action = self._pick_policy.get_action(observation)
        except Exception as exc:  # the expert's own failures end the chain; the record keeps the message
            message = str(exc)
            self.pick_result["error_type"] = type(exc).__name__
            self.pick_result["error_message"] = message[:300]
            if "out of memory" in message:
                self.pick_result["gpu_free_gb_at_error"] = self._gpu_free_gb()
                return self._fail(ChainStage.PICK, "gpu_out_of_memory")
            if "Max planning reattempts reached" in message:
                return self._fail(ChainStage.PICK, "pick_planner_failed")
            if "no planned trajectory" in message:
                return self._fail(ChainStage.PICK, "pick_no_trajectory")
            log.exception("[CHAIN] pick expert error")
            return self._fail(ChainStage.PICK, "pick_expert_error")
        if action.get("done", False):
            lifted = bool(self.task.object_lifted())
            self.pick_result["lifted"] = lifted
            self.pick_result["arm"] = self._pick_policy.arm_side
            if not lifted:
                return self._fail(ChainStage.PICK, "object_not_lifted")
            self._enter(ChainStage.DONE)
            return self._done_action(chain_success=True)
        return action

    # ---- main ---------------------------------------------------------------------------
    def get_action(self, observation):
        self._count()
        if self.stage in (ChainStage.NAVIGATE_DOOR, ChainStage.FINAL_ALIGN, ChainStage.DOOR_OPENING):
            door_steps = self.stage_steps.get(ChainStage.DOOR_OPENING.value, 0)
            if door_steps > self.config.policy_config.door_max_steps:
                # The door expert can loop in recovery until the horizon (2382 steps in pilot 7055439);
                # successful door stages there took at most 463 steps.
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
            self.stage = self._door_stage()
            return action
        if self.stage == ChainStage.RETRACT:
            return self._retract_action()
        if self.stage == ChainStage.NAVIGATE_OBJECT:
            return self._object_navigation_action()
        if self.stage == ChainStage.APPROACH:
            return self._approach_action()
        if self.stage == ChainStage.PICK:
            return self._pick_action(observation)
        return self._done_action()
