"""Navigate -> open door -> navigate -> pick, as one task in one continuous simulation.

Extends LRL's ``NavToDoorOpeningTask`` (navigate, then open a door) with a pick target in
the room behind the door. Success: the door was opened (at least the door task's
openness threshold) and the object is lifted by the robot only (MolmoBot's pick test).

navigate>pick (task_config.chain_template = NAV_PICK_TEMPLATE) uses the same class without the door
stage: the door slot holds an unused closed door, or no door at all in a house without a door body
(door_body_name None), and success is the pick test alone.
"""
from typing import Any

import mujoco
import numpy as np

from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
from molmo_spaces.env.abstract_sensors import SensorSuite
from molmo_spaces.env.data_views import MlSpacesObject
from molmo_spaces.env.rby1_sensors import get_rby1_door_opening_sensors
from molmo_spaces.env.sensors import GraspStateSensor, TCPPoseSensor
from molmo_spaces.tasks.opening_tasks import DoorOpeningTask
from molmo_spaces.tasks.task import BaseMujocoTask

from lrl_molmospaces_extensions.tasks.nav_to_door_opening_task import (
    NavToDoorOpeningTask,
    NavToDoorOpeningTaskConfig,
)

from chain_data.rooms import room_words
from chain_data.templates import DOOR_TEMPLATE, NAV_PICK_TEMPLATE  # noqa: F401 (re-exported)


class NavDoorPickTaskConfig(NavToDoorOpeningTaskConfig):
    chain_template: str = DOOR_TEMPLATE
    template_fallback: str | None = None  # why a scheduled door trial ran navigate>pick (sampler rejection key)
    # Pick target (same fields as MolmoSpaces' PickTaskConfig, used by its cuRobo pick expert).
    pickup_obj_name: str | None = None
    pickup_obj_start_pose: list[float] | None = None
    pickup_obj_goal_pose: list[float] | None = None
    place_receptacle_name: str | None = None
    receptacle_name: str | None = None
    succ_pos_threshold: float = 0.01  # lift height (m), as in PickTaskConfig
    # Chain bookkeeping (privileged; labels only).
    pick_approach_pose: list[float] | None = None  # world x, y, yaw the pick expert starts from
    start_room_id: str | None = None
    start_room_type: str | None = None
    pick_room_id: str | None = None
    pick_room_type: str | None = None
    pickup_obj_height_above_base: float | None = None


class NavDoorPickTask(NavToDoorOpeningTask):
    def __init__(self, env, exp_config: MlSpacesExpConfig) -> None:
        if exp_config.task_config.door_body_name is None:
            self._init_without_door(env, exp_config)
        else:
            super().__init__(env, exp_config)
        self.chain_door_opened = False  # set by the chain expert once the door is verified open

    def _init_without_door(self, env, exp_config: MlSpacesExpConfig) -> None:
        """navigate>pick in a house with no door body: DoorOpeningTask.__init__ without its door part.

        Door queries answer "no door": door_object None, open fraction 0, no handle, never grasped.
        """
        sensor_suite = self._create_sensor_suite_from_config(exp_config) if exp_config.task_config.use_sensors \
            else None
        BaseMujocoTask.__init__(self, env, exp_config, sensor_suite)
        self.exp_config = exp_config
        self.door_object = None
        self.door_opened = False
        self.current_door_joint_state = np.array([0.0])
        for robot in self.env.robots:  # as DoorOpeningTask.__init__: base pose, controller reset, head noop
            robot.set_world_pose(exp_config.task_config.robot_base_pose)
            for _, controller in robot._controllers.items():
                controller.reset()
            if "head" in robot.robot_view.move_group_ids():
                head = robot.robot_view.get_move_group("head")
                head.ctrl = head.noop_ctrl
        mujoco.mj_forward(self.env.mj_model, self.env.mj_datas[0])
        self._use_other_side_handle = False
        self._is_pushing_door = False
        self.nav_objs = [[] for _ in self._env.mj_datas]

    @property
    def has_door(self) -> bool:
        return getattr(self, "door_object", None) is not None

    def get_door_open_percentage(self) -> float:
        return super().get_door_open_percentage() if self.has_door else 0.0

    def get_door_joint_position(self):
        return super().get_door_joint_position() if self.has_door else None

    def get_door_handle_position(self):
        return super().get_door_handle_position() if self.has_door else None

    def handle_grasped(self) -> bool:
        return super().handle_grasped() if self.has_door else False

    def get_obs_scene(self) -> dict:
        if self.has_door:
            return self._chain_obs_scene(super().get_obs_scene())
        obs_scene = super(NavToDoorOpeningTask, self).get_obs_scene()  # skip LRL's door fields
        obs_scene.update(target_door_name=None, task_object_names=self.get_task_objects())
        return self._chain_obs_scene(obs_scene)

    def refresh_door_opening_side(self) -> None:
        """policy.door_side_from_reset: LRL's refresh at the door handoff calls check_if_use_flip_side_handle,
        which builds the handle target with the current flag and answers "flip relative to it", and stores the
        answer as the absolute flag. A flag set True at task creation therefore turns the gripper to the far
        side of the leaf. Upstream (OpeningTask) resets the flag to False before the check; same here.
        """
        if not self.has_door:
            return
        policy_config = getattr(self.config, "policy_config", None)
        if getattr(policy_config, "door_side_from_reset", False):
            self._use_other_side_handle = False
        super().refresh_door_opening_side()

    def _create_sensor_suite_from_config(self, exp_config: MlSpacesExpConfig) -> SensorSuite:
        sensors = get_rby1_door_opening_sensors(exp_config)
        # The cuRobo pick expert reads "tcp_pose" (as in MolmoSpaces pick data generation).
        sensors.append(TCPPoseSensor(uuid="tcp_pose"))
        sensors.append(GraspStateSensor(object_name=exp_config.task_config.pickup_obj_name,
                                        uuid="grasp_state_pickup_obj"))
        return SensorSuite(sensors)

    def get_task_objects(self, batch_index: int = 0) -> dict[str, str]:
        task_objects = super().get_task_objects(batch_index) if self.has_door else {}
        self.deduplicate_task_objects_name(self.config.task_config, "pickup_obj_name", task_objects, "pickup_obj")
        return task_objects

    def object_expression(self) -> str:
        expressions = self.config.task_config.referral_expressions or {}
        return expressions.get("pickup_obj_name") or "object"

    @property
    def uses_door(self) -> bool:
        return (self.config.task_config.chain_template or DOOR_TEMPLATE) == DOOR_TEMPLATE

    def get_task_description(self) -> str:
        room = room_words(self.config.task_config.pick_room_type)
        if not self.uses_door:
            return f"Pick up the {self.object_expression()} in the {room}"
        return f"Open the door to the {room} and pick up the {self.object_expression()}"

    def door_open_now(self) -> bool:
        return bool(self.has_door and DoorOpeningTask.judge_success(self))

    def pickup_position(self) -> np.ndarray:
        """World position of the object to pick (simulator truth: scoring and records only)."""
        return np.asarray(MlSpacesObject(data=self._env.mj_datas[0], object_name=self.config.task_config.pickup_obj_name)
                          .position, dtype=float)

    def object_lifted(self) -> bool:
        """MolmoBot's pick success: the object touches only the robot and is lifted >= threshold."""
        data = self._env.mj_datas[0]
        pickup_obj = MlSpacesObject(data=data, object_name=self.config.task_config.pickup_obj_name)
        lift = pickup_obj.position[2] - self.config.task_config.pickup_obj_start_pose[2]
        model = data.model
        robot_root = model.body_rootid[int(self.env.current_robot.robot_view.base.root_body_id)]
        robot_contact = False
        for contact in data.contact:
            root1 = model.body_rootid[model.geom_bodyid[contact.geom1]]
            root2 = model.body_rootid[model.geom_bodyid[contact.geom2]]
            if (root1 == pickup_obj.body_id) ^ (root2 == pickup_obj.body_id):
                other = root1 if root1 != pickup_obj.body_id else root2
                if other != robot_root:
                    return False
                robot_contact = True
        return bool(robot_contact and lift >= self.config.task_config.succ_pos_threshold)

    def judge_success(self) -> bool:
        if not self.uses_door:
            return bool(self.object_lifted())
        door_opened = self.chain_door_opened or self.door_open_now()
        return bool(door_opened and self.object_lifted())

    def get_info(self) -> list[dict[str, Any]]:
        info = super().get_info()
        door_now = self.door_open_now()
        lifted = self.object_lifted()
        for entry in info:
            entry.update(chain_door_opened=bool(self.chain_door_opened or door_now), object_lifted=lifted)
        return info

    def _chain_obs_scene(self, obs_scene: dict) -> dict:
        task_config = self.config.task_config
        obs_scene.update(
            text=self.get_task_description(),
            object_name=task_config.pickup_obj_name,
            pickup_obj_name=task_config.pickup_obj_name,
            pickup_obj_expression=self.object_expression(),
            receptacle_name=task_config.receptacle_name,
            pick_approach_pose=task_config.pick_approach_pose,
            start_room_id=task_config.start_room_id,
            start_room_type=task_config.start_room_type,
            pick_room_id=task_config.pick_room_id,
            pick_room_type=task_config.pick_room_type,
            pickup_obj_height_above_base=task_config.pickup_obj_height_above_base,
            chain_template=task_config.chain_template or DOOR_TEMPLATE,
            template_fallback=task_config.template_fallback,
        )
        return obs_scene
