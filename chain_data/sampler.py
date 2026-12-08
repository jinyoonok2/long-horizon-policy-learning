"""Chain sampler: a far start, a door next to the start room, a pick target in the room behind it.

Built on LRL's ``NavToDoorOpeningTaskSampler`` (door choice, far robot start, map
connectivity). A start is kept only if the robot stands in one of the door's two rooms; the
other room is the pick room. The pick target follows MolmoSpaces' pick sampler rules
(movable object with valid grasps, not blacklisted, mass limit, supported, non-colliding
grasps from the approach pose). The approach pose is sampled like the pick sampler does
(0-0.7 m, facing the object) but at the robot's floor height, so only objects 0.50-1.05 m
above the base qualify: the range MolmoBot's pick data covers (base z = object z - 0.75 +
U(-0.30, 0.25)).

Templates (sampler.template_schedule, per trial of a house): the door chain above, or
navigate>pick (same pick rules, start 2-6 m from the object in the pick room's open area). A
scheduled door trial falls back to navigate>pick in a house without a door chain.
"""
from collections import Counter
import json
import logging
from pathlib import Path

import mujoco
import numpy as np

from molmo_spaces.env.arena.arena_utils import modify_mjmodel_thor_articulated
from molmo_spaces.env.data_views import Door
from molmo_spaces.env.object_manager import Context
from molmo_spaces.tasks.pick_task_sampler import PickTaskSampler
from molmo_spaces.tasks.task_sampler_errors import HouseInvalidForTask, RobotPlacementError
from molmo_spaces.utils.grasp_sample import (
    get_noncolliding_grasp_mask,
    has_valid_grasp_file,
    load_grasps_for_object,
)
from molmo_spaces.utils.mujoco_scene_utils import get_supporting_geom
from molmo_spaces.utils.pose import pos_quat_to_pose_mat, pose_mat_to_7d

from lrl_molmospaces_extensions.tasks.nav_to_door_opening_task_sampler import (
    NavToDoorOpeningTaskSampler,
    NavToDoorOpeningTaskSamplerConfig,
)

from chain_data.rooms import HouseRooms
from chain_data.templates import DOOR_TEMPLATE, NAV_PICK_TEMPLATE

log = logging.getLogger(__name__)


def start_pushes_door(model, data, door_name: str, start_xy) -> bool:
    """True if the leaf swings away from the start's side of the doorway (the robot pushes it).

    Side: the doorway frame's thin horizontal axis (static geoms of the door's root body); swing: the
    leaf's collidable geoms' mean position, hinge at 0 vs 0.5 rad.
    """
    from molmo_spaces.utils.mj_model_and_data_utils import descendant_geoms, geom_aabb

    from chain_data.policy import static_collision_geoms

    body = model.body(door_name).id
    static = static_collision_geoms(model)
    frame = static[model.body_rootid[model.geom_bodyid[static]] == model.body_rootid[body]]
    center, size = geom_aabb(model, data, [int(g) for g in frame])
    normal = np.zeros(2)
    normal[int(np.argmin(size[:2]))] = 1.0
    hinge = [j for j in range(model.njnt) if model.jnt_bodyid[j] == body][0]
    leaf = [g for g in descendant_geoms(model, body, visual_only=False)
            if model.geom_contype[g] or model.geom_conaffinity[g]]
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    centres = []
    for angle in (0.0, 0.5):
        scratch.qpos[model.jnt_qposadr[hinge]] = angle
        mujoco.mj_kinematics(model, scratch)
        centres.append(scratch.geom_xpos[leaf, :2].mean(axis=0))
    side = np.dot(np.asarray(start_xy, dtype=float)[:2] - center[:2], normal)
    swing = np.dot(centres[1] - centres[0], normal)
    return bool(side * swing < 0)


class NoDoor:
    """Stand-in returned for navigate>pick in a house without a door body.

    MolmoSpaces' door sampler copies the door's name and hinge range into the task config; with this the
    task gets door_body_name None and NavDoorPickTask builds itself without a door.
    """

    name = None

    @staticmethod
    def get_hinge_joint_index() -> int:
        return 0

    @staticmethod
    def get_joint_range(index: int) -> tuple[float, float]:
        return (0.0, 0.0)


class NavDoorPickTaskSamplerConfig(NavToDoorOpeningTaskSamplerConfig):
    pickup_types: list[str] = []  # any type, as RBY1 pick data generation
    pick_mass_limit: float = 100.0
    pick_height_range: tuple[float, float] = (0.50, 1.05)  # object z - base z
    pick_approach_radius_range: tuple[float, float] = (0.0, 0.7)
    pick_approach_tries: int = 10
    pick_approach_candidates: int = 4  # placements per object until one keeps the real base clear
    pick_approach_base_margin_m: float = 0.03  # clearance of the RB-Y1 base box from static geometry
    # Pick-only n/o/q: every pregrasp IK failed for the two lowest targets (0.52 m remote on a coffee table,
    # 0.62 m laptop) with the torso locked at 0 (a 0.57 m tennis racket planned but was never lifted).
    pick_min_height_above_base_m: float = 0.65
    # The pick expert plans up to 32 pregrasps (4 batches of 8); v9 house 13 had 2 free grasps of 512
    # and both plans failed. MolmoSpaces' own check only requires one.
    pick_min_noncolliding_grasps: int = 16
    max_pick_objects_per_start: int = 8
    max_chain_start_attempts: int = 30
    # "push": keep only starts from which the door is pushed (leaf swings away from the start side). j-l:
    # the door stage passed 20/28 pushed doors and 14/47 pulled ones (planning failures, arm-leaf contact).
    door_direction: str = "any"
    grasp_check_count: int = 512
    # MolmoSpaces' RB-Y1 holonomic base: slide joints and actuators stop at +-25 m (robots/rby1.py); house 8's
    # floor reaches 32.5 m and its chains stuck at y = 25.000 (j, k, l, n, r). Houses whose floor polygons
    # reach beyond this are skipped (4 of 172 cached train houses). None: no check.
    max_floor_coordinate_m: float | None = None
    # MolmoSpaces seeds the global RNGs once per sampler; the rollout then draws from the same RNGs. So the
    # task of trial 2 depended on how trial 1 ran: pilots r and t (same seed, same code) drew the same
    # trial-1 task in all 20 houses but a different trial-2 task in 10 of 20. True: reseed at every
    # sample_task call from (config seed, house, recorded trials, calls since the last record).
    reseed_each_trial: bool = True
    # THOR door assets (e.g. "Doorway_4") the chain may use: None = all; exclude_door_assets is applied after it.
    door_assets: list[str] | None = None
    exclude_door_assets: list[str] = []
    # Chain template of each trial: trial k of a house (k recorded trials before it) uses
    # template_schedule[k % len]. Templates: task.DOOR_TEMPLATE, task.NAV_PICK_TEMPLATE.
    template_schedule: list[str] = ["navigate>open_door>navigate>pick"]
    # A door trial in a house without a door chain (no interior door next to a room with pick candidates,
    # or none of the allowed assets) runs navigate>pick instead. Wave 1: 119 of 480 houses had no
    # interior door with a leaf (86 of them are one-room houses).
    nav_pick_fallback: bool = True
    # navigate>pick start: sampled 2-6 m around the object (as the door start around the door), at least
    # nav_pick_min_start_distance_m from the approach pose, in the pick room or a room joined to it by
    # openings without a leaf (Doorframe_*), so the route never needs a closed door.
    nav_pick_start_radius_range: tuple[float, float] = (2.0, 6.0)
    nav_pick_min_start_distance_m: float = 1.5
    nav_pick_start_tries: int = 10


class NavDoorPickTaskSampler(NavToDoorOpeningTaskSampler):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.rooms: HouseRooms | None = None
        self.pick_candidates: list[dict] = []
        self.rejections: Counter[str] = Counter()
        self.trial_index = 0
        self.house_trials: Counter[int] = Counter()
        self.sample_calls: Counter[tuple] = Counter()

    def sample_task(self, force_advance_scene=False, house_index=None, variant: str = "ceiling"):
        """Reseed first (sampler.reseed_each_trial), so a trial's task does not depend on earlier rollouts.

        The seed depends on the recorded trials of the house and on the sampling calls since the last
        record, so a rejected draw is followed by a different one, and the same plan draws the same tasks.
        """
        if self.config.task_sampler_config.reseed_each_trial and self.config.seed is not None:
            house = self.current_house_index if house_index is None else house_index
            key = (-1 if house is None else int(house), self.house_trials[house])
            self.sample_calls[key] += 1
            entropy = [int(self.config.seed), key[0] + 1, key[1], self.sample_calls[key]]
            self.seed_task_sampling(int(np.random.SeedSequence(entropy).generate_state(1)[0] % 2**31))
        return super().sample_task(force_advance_scene=force_advance_scene, house_index=house_index,
                                   variant=variant)

    def is_house_sampling_complete(self, house_index: int | None = None) -> bool:
        """True once samples_per_house trials are recorded for the house (LRL runner stop hook).

        LRL's runner writes every trial to its own checkpoint and never fills the list that its
        samples_per_house check counts, so a house ran until 10 sampling failures in a row (pilot
        v3: up to 5 trials in one house, 1 in another). After HouseInvalidForTask the runner calls
        this and ends the house when it returns True. (LRL uses it only with enumerate_all_doors.)
        """
        house = self.current_house_index if house_index is None else house_index
        return self.house_trials[house] >= self.config.task_sampler_config.samples_per_house

    # ---- scene ---------------------------------------------------------------------------
    def add_auxiliary_objects(self, spec) -> None:
        super().add_auxiliary_objects(spec)
        if self.config.policy_config is not None:
            self.config.policy_config.policy_cls.add_auxiliary_objects(self.config, spec)

    def has_valid_grasp_file(self, pickup_obj, asset_uid):
        return has_valid_grasp_file(asset_uid)

    def init_scene(self, env) -> None:
        super().init_scene(env)
        modify_mjmodel_thor_articulated(env.mj_model, env.mj_datas[0])  # as MolmoSpaces' pick sampler
        self.rooms = HouseRooms(env.current_model_path, env.current_scene_metadata)
        self.rejections = Counter()
        # MolmoSpaces' pick candidate filter, applied to this house once.
        try:
            objects = PickTaskSampler._get_scene_objects(
                self, env, mass_limit=self.config.task_sampler_config.pick_mass_limit)
        except HouseInvalidForTask:
            objects = []  # reported when the house is sampled
        self.pick_candidates = []
        for obj in objects:
            position = np.asarray(obj.position, dtype=float)
            room = self.rooms.room_at(position[:2])
            if room is not None:
                self.pick_candidates.append(dict(name=obj.name, room=room, z=float(position[2])))
        log.info("[CHAIN] house %s: %d pick candidates in rooms, %d doors with two rooms",
                 self.current_house_index, len(self.pick_candidates),
                 sum(self.rooms.door_pair(d) is not None for d in self.rooms.door_rooms))

    # ---- outcome records -----------------------------------------------------------------
    def _house_dir(self) -> Path:
        return Path(self.config.output_dir) / "chain_records" / f"house_{self.current_house_index}"

    def _write_sampling_summary(self) -> None:
        self._atomic_write_json(self._house_dir() / "sampling.json",
                                dict(house_index=self.current_house_index, rejections=dict(self.rejections),
                                     pick_candidates=len(self.pick_candidates)))

    def report_rollout_result(self, task, success: bool, *, seed=None, termination_reason="completed",
                              exception=None):
        policy = getattr(task, "_registered_policy", None)
        task_config = task.config.task_config
        self.trial_index += 1
        self.house_trials[self.current_house_index] += 1
        template = getattr(task_config, "chain_template", None) or DOOR_TEMPLATE
        uses_door = template == DOOR_TEMPLATE
        record = dict(
            schema_version=3, head_depth_format="mkv_ffv1_uint16_mm", chain_template=template, template_fallback=getattr(task_config, "template_fallback", None),
            house_index=self.current_house_index, trial=self.trial_index, seed=seed,
            success=bool(success), termination_reason=termination_reason,
            exception_type=type(exception).__name__ if exception is not None else None,
            exception_message=str(exception) if exception is not None else None,
            steps=int(task.num_steps_taken()) if hasattr(task, "num_steps_taken") else None,
            # navigate>pick: the door task's door slot holds an unused closed door (task_door_body_name).
            door_body_name=task_config.door_body_name if uses_door else None,
            door_rooms=self.rooms.door_pair(task_config.door_body_name) if uses_door else None,
            task_door_body_name=task_config.door_body_name,
            start_room=task_config.start_room_type, pick_room=task_config.pick_room_type,
            pickup_obj_name=task_config.pickup_obj_name, instruction=task.get_task_description(),
            pickup_obj_height_above_base=task_config.pickup_obj_height_above_base,
            robot_base_pose=task_config.robot_base_pose, pick_approach_pose=task_config.pick_approach_pose,
            door_push=bool(task._is_pushing_door) if uses_door else None,
            chain=policy.chain_record() if hasattr(policy, "chain_record") else None,
            h5_saved=False, h5_path=None,
        )
        path = self._house_dir() / f"trial_{self.trial_index:03d}.json"
        self._atomic_write_json(path, record)
        return path

    # ---- sampling ------------------------------------------------------------------------
    def _pick_room_has_candidates(self, door_name: str) -> bool:
        pair = self.rooms.door_pair(door_name)
        rooms = {c["room"] for c in self.pick_candidates}
        return pair is not None and (pair[0] in rooms or pair[1] in rooms)

    @staticmethod
    def _door_asset(env, door_body_name: str) -> str | None:
        """THOR door asset id (e.g. Doorway_4) of a doorway body, from the scene metadata name map."""
        for entry in (env.current_scene_metadata or {}).get("objects", {}).values():
            if door_body_name in entry.get("name_map", {}).get("bodies", {}):
                return entry.get("asset_id")
        return None

    def _sample_door_and_place_robot(self, env, door_body_names: list[str]):
        if self.is_house_sampling_complete():
            raise HouseInvalidForTask(f"{self.house_trials[self.current_house_index]} trials recorded "
                                      "(samples_per_house)")
        limit = self.config.task_sampler_config.max_floor_coordinate_m
        if limit is not None:
            extent = max(float(np.abs(room["polygon"]).max()) for room in self.rooms.rooms.values())
            if extent > limit:
                self.rejections["house_beyond_base_range"] += 1
                self._write_sampling_summary()
                raise HouseInvalidForTask(f"floor reaches {extent:.1f} m, beyond the base's {limit} m range")
        task_config = self.config.task_config
        template = self.scheduled_template()
        task_config.chain_template = template
        task_config.template_fallback = None
        if template == NAV_PICK_TEMPLATE:
            return self._sample_nav_pick_start(env, door_body_names)
        if template != DOOR_TEMPLATE:
            raise ValueError(f"unknown chain template {template!r}")
        doors = [d for d in door_body_names if self._pick_room_has_candidates(d)]
        include = self.config.task_sampler_config.door_assets
        exclude = set(self.config.task_sampler_config.exclude_door_assets)
        no_door = None
        if include is not None or exclude:
            assets = {d: self._door_asset(env, d) for d in doors}
            kept = [d for d in doors if (include is None or assets[d] in include) and assets[d] not in exclude]
            if not kept and doors:
                no_door = ("house_no_door_of_allowed_asset",
                           f"no door of the allowed assets (doors: {sorted(set(assets.values()))})")
            doors = kept
        if not doors and no_door is None:
            no_door = ("house_no_door_to_pick_room", "no interior door next to a room with pickable objects")
        if no_door is not None:
            self.rejections[no_door[0]] += 1
            if self.config.task_sampler_config.nav_pick_fallback:
                task_config.chain_template = NAV_PICK_TEMPLATE
                task_config.template_fallback = no_door[0]
                return self._sample_nav_pick_start(env, door_body_names)
            self._write_sampling_summary()
            raise HouseInvalidForTask(no_door[1])
        for _ in range(self.config.task_sampler_config.max_chain_start_attempts):
            try:
                door = super()._sample_door_and_place_robot(env, list(doors))
            except RobotPlacementError:
                self.rejections["door_start_placement_failed"] += 1
                continue
            robot_position = env.current_robot.robot_view.base.pose[:3, 3].copy()
            start_room = self.rooms.room_at(robot_position[:2])
            pair = self.rooms.door_pair(door.name)
            if start_room not in pair:
                self.rejections["start_not_in_door_room"] += 1
                continue
            if self.config.task_sampler_config.door_direction == "push" and not start_pushes_door(
                    env.current_model, env.current_data, door.name, robot_position[:2]):
                self.rejections["door_would_be_pulled"] += 1
                continue
            pick_room = pair[1] if start_room == pair[0] else pair[0]
            target = self._choose_pick_target(env, pick_room, robot_position)
            if target is None:
                continue
            for key, value in target.items():
                setattr(task_config, key, value)
            task_config.start_room_id = start_room
            task_config.start_room_type = self.rooms.room_type(start_room)
            task_config.pick_room_id = pick_room
            task_config.pick_room_type = self.rooms.room_type(pick_room)
            tracked = list(task_config.tracked_object_names or [])
            task_config.tracked_object_names = tracked + [target["pickup_obj_name"]]
            self.rejections["accepted"] += 1
            self._write_sampling_summary()
            log.info("[CHAIN] start in %s, door %s, pick %s in %s (%.2f m above base)", task_config.start_room_type,
                     door.name, target["pickup_obj_name"], task_config.pick_room_type,
                     target["pickup_obj_height_above_base"])
            return door
        self._write_sampling_summary()
        raise RobotPlacementError("no feasible navigate-door-navigate-pick start")

    def scheduled_template(self) -> str:
        schedule = self.config.task_sampler_config.template_schedule
        return schedule[self.house_trials[self.current_house_index] % len(schedule)]

    def _sample_nav_pick_start(self, env, door_body_names: list[str]):
        """navigate>pick: a pick target anywhere in the house and a start 2-6 m from it.

        The task class is the door task: its door slot gets a door body kept closed and never used (an
        exterior door when there is one; the record marks it unused), or NoDoor in a house without door
        bodies, which makes the task build itself without a door. The start
        must lie in the pick room's open area (rooms joined by openings without a leaf), so the route
        needs no closed door; the chain expert also blocks every closed leaf in its A* grid.
        """
        sampler_config = self.config.task_sampler_config
        task_config = self.config.task_config
        if door_body_names:
            door_name = sorted(door_body_names, key=lambda d: (self.rooms.door_pair(d) is not None, d))[0]
            door = Door(door_name, env.mj_datas[0])
            door.set_joint_position(door.get_hinge_joint_index(), 0.0)
        else:
            door = NoDoor()  # wave 1's no-door houses have no door body at all (exterior doors are not bodies)
        robot_view = env.current_robot.robot_view
        floor_z = float(robot_view.base.pose[2, 3])
        low, high = sampler_config.pick_height_range
        candidates = [c for c in self.pick_candidates if low <= c["z"] - floor_z <= high]
        if not candidates:
            self.rejections["nav_pick_no_object_in_height_range"] += 1
            self._write_sampling_summary()
            raise HouseInvalidForTask("no pick candidate in the height range")
        order = np.random.permutation(len(candidates))
        for attempt in range(sampler_config.max_chain_start_attempts):
            candidate = candidates[int(order[attempt % len(order)])]
            pick_room = candidate["room"]
            area = self.rooms.open_area(pick_room)
            obj_position = np.asarray(
                env.object_managers[env.current_batch_index].get_object_by_name(candidate["name"]).position,
                dtype=float)
            placed = env.place_robot_near(
                robot_view=robot_view, target=obj_position, max_tries=sampler_config.nav_pick_start_tries,
                sampling_radius_range=sampler_config.nav_pick_start_radius_range,
                robot_safety_radius=sampler_config.robot_safety_radius, preserve_z=floor_z, face_target=False,
                check_camera_visibility=False)
            if not placed:
                self.rejections["nav_pick_start_placement_failed"] += 1
                continue
            robot_position = robot_view.base.pose[:3, 3].copy()
            start_room = self.rooms.room_at(robot_position[:2])
            if start_room not in area:
                self.rejections["nav_pick_start_outside_open_area"] += 1
                continue
            target = self._try_pick_object(env, candidate["name"], pick_room, robot_position)
            if target is None:
                continue
            distance = float(np.linalg.norm(np.asarray(target["pick_approach_pose"][:2]) - robot_position[:2]))
            if distance < sampler_config.nav_pick_min_start_distance_m:
                self.rejections["nav_pick_start_too_close"] += 1
                continue
            for key, value in target.items():
                setattr(task_config, key, value)
            task_config.start_room_id = start_room
            task_config.start_room_type = self.rooms.room_type(start_room)
            task_config.pick_room_id = pick_room
            task_config.pick_room_type = self.rooms.room_type(pick_room)
            tracked = list(task_config.tracked_object_names or [])
            task_config.tracked_object_names = tracked + [target["pickup_obj_name"]]
            self.rejections["accepted_nav_pick"] += 1
            self._write_sampling_summary()
            log.info("[CHAIN] navigate>pick (fallback %s): start in %s, pick %s in %s, %.2f m to the approach pose",
                     task_config.template_fallback, task_config.start_room_type, target["pickup_obj_name"],
                     task_config.pick_room_type, distance)
            return door
        self._write_sampling_summary()
        raise RobotPlacementError("no feasible navigate-pick start")

    def _choose_pick_target(self, env, pick_room: str, robot_position: np.ndarray) -> dict | None:
        sampler_config = self.config.task_sampler_config
        low, high = sampler_config.pick_height_range
        candidates = [c for c in self.pick_candidates if c["room"] == pick_room]
        if not candidates:
            self.rejections["pick_room_no_candidates"] += 1
            return None
        candidates = [c for c in candidates if low <= c["z"] - robot_position[2] <= high]
        if not candidates:
            self.rejections["pick_room_no_object_in_height_range"] += 1
            return None
        order = np.random.permutation(len(candidates))[: sampler_config.max_pick_objects_per_start]
        for index in order:
            target = self._try_pick_object(env, candidates[index]["name"], pick_room, robot_position)
            if target is not None:
                return target
        return None

    def _place_for_pick(self, env, obj, robot_position: np.ndarray) -> np.ndarray | None:
        """Approach pose as MolmoSpaces' pick sampler places the robot, with the real base kept clear.

        place_robot_near keeps a 0.35 m radius free, but the RB-Y1 base box reaches 0.47 m at its
        corners; in pilot v7 approach poses overlapped a chest of drawers (house 1) and the pick
        expert's base could not move. A placement is kept only if no static geometry at base height
        is within the margin of the base box; up to pick_approach_candidates placements are tried.
        """
        from chain_data.config import ChainPolicyConfig
        from chain_data.policy import base_slab_cuboids, static_collision_geoms, turn_point_offset

        sampler_config = self.config.task_sampler_config
        model, data = env.current_model, env.current_data
        if getattr(self, "_static_geoms_model", None) is not model:
            self._static_geoms, self._static_geoms_model = static_collision_geoms(model), model
        policy_config = self.config.policy_config or ChainPolicyConfig()
        robot_view = env.current_robot.robot_view
        for _ in range(sampler_config.pick_approach_candidates):
            placed = env.place_robot_near(
                robot_view=robot_view, target=obj, max_tries=sampler_config.pick_approach_tries,
                sampling_radius_range=sampler_config.pick_approach_radius_range,
                robot_safety_radius=sampler_config.robot_safety_radius,
                preserve_z=float(robot_position[2]), face_target=True,
            )
            if not placed:
                self.rejections["pick_approach_placement_failed"] += 1
                return None
            pose = robot_view.base.pose.copy()
            _, stats = base_slab_cuboids(model, data, pose, self._static_geoms, policy_config.base_obstacle_radius_m,
                                         policy_config.base_obstacle_top_m, policy_config.base_obstacle_min_height_m,
                                         0, margin=sampler_config.pick_approach_base_margin_m,
                                         from_floor=policy_config.pick_base_obstacle_from_floor)
            if stats["dropped_overlap"]:
                self.rejections["pick_approach_base_overlap"] += 1
                continue
            approach = [float(pose[0, 3]), float(pose[1, 3]), float(np.arctan2(pose[1, 0], pose[0, 0]))]
            offset, _ = turn_point_offset(model, data, self._static_geoms, approach, float(pose[2, 3]),
                                          policy_config.pre_approach_offsets_m, policy_config)
            if offset is None:
                self.rejections["pick_approach_no_turn_room"] += 1
                continue
            return pose
        return None

    def _try_pick_object(self, env, name: str, pick_room: str, robot_position: np.ndarray) -> dict | None:
        sampler_config = self.config.task_sampler_config
        om = env.object_managers[env.current_batch_index]
        model, data = env.current_model, env.current_data
        obj = om.get_object_by_name(name)
        position = np.asarray(obj.position, dtype=float)
        if position[2] - robot_position[2] < sampler_config.pick_min_height_above_base_m:
            self.rejections["pick_too_low"] += 1
            return None
        supporting_geom = get_supporting_geom(data, om.get_object_body_id(name))
        if supporting_geom is None or supporting_geom < 1:
            self.rejections["pick_no_support"] += 1
            return None

        robot_view = env.current_robot.robot_view
        saved = (data.qpos.copy(), data.qvel.copy(), data.mocap_pos.copy(), data.mocap_quat.copy())
        try:
            pose = self._place_for_pick(env, obj, robot_position)
            if pose is None:
                return None
            approach = [float(pose[0, 3]), float(pose[1, 3]), float(np.arctan2(pose[1, 0], pose[0, 0]))]
            if self.rooms.room_at(approach[:2]) != pick_room:
                self.rejections["pick_approach_outside_pick_room"] += 1
                return None
            if not self._positions_are_connected(pose[:3, 3], robot_position):
                self.rejections["pick_approach_not_connected"] += 1
                return None
            mujoco.mj_forward(model, data)
            asset_uid = self.get_asset_uid_from_object(env, name)
            if asset_uid:
                try:
                    _, grasps = load_grasps_for_object(asset_uid, sampler_config.grasp_check_count)
                    if len(grasps) > 0:
                        world = pos_quat_to_pose_mat(obj.position, obj.quat) @ grasps
                        free = int(np.sum(get_noncolliding_grasp_mask(model, data, world, 64)))
                        if free < sampler_config.pick_min_noncolliding_grasps:
                            self.rejections["pick_few_noncolliding_grasps"] += 1
                            return None
                except KeyError:
                    log.debug("grasp collision bodies missing; grasp check skipped for %s", name)
                except ValueError:
                    self.rejections["pick_no_grasps"] += 1
                    return None
        finally:
            data.qpos[:], data.qvel[:] = saved[0], saved[1]
            data.mocap_pos[:], data.mocap_quat[:] = saved[2], saved[3]
            mujoco.mj_forward(model, data)

        start_pose = pose_mat_to_7d(obj.pose)
        goal_pose = start_pose.copy()
        goal_pose[2] += 0.05  # as MolmoSpaces' pick sampler
        bench_body = int(model.geom_bodyid[supporting_geom])
        receptacle = model.body(int(model.body_rootid[bench_body])).name
        context = om.get_context_objects(name, Context.BENCH, bench_geom_ids=[bench_body])
        if name not in {o.name for o in context}:
            context.append(om.get_object(name))
        priority, filtered = PickTaskSampler._generate_referral_expressions(self, env, name, context)
        self.config.task_config.referral_expressions["pickup_obj_name"] = om.sample_expression(filtered)
        self.config.task_config.referral_expressions_priority["pickup_obj_name"] = priority
        return dict(pickup_obj_name=name, pickup_obj_start_pose=start_pose.tolist(),
                    pickup_obj_goal_pose=goal_pose.tolist(), receptacle_name=receptacle,
                    pick_approach_pose=approach,
                    pickup_obj_height_above_base=float(position[2] - robot_position[2]))
