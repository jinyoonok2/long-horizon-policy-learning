"""Navigate -> open door -> navigate -> pick, as one task in one continuous simulation.

Extends LRL's ``NavToDoorOpeningTask`` (navigate, then open a door) with a pick target in
the room behind the door. Success: the door was opened (at least the door task's
openness threshold) and the object is lifted by the robot only (MolmoBot's pick test).
"""
from typing import Any

from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
from molmo_spaces.env.abstract_sensors import SensorSuite
from molmo_spaces.env.data_views import MlSpacesObject
from molmo_spaces.env.rby1_sensors import get_rby1_door_opening_sensors
from molmo_spaces.env.sensors import GraspStateSensor, TCPPoseSensor
from molmo_spaces.tasks.opening_tasks import DoorOpeningTask

from lrl_molmospaces_extensions.tasks.nav_to_door_opening_task import (
    NavToDoorOpeningTask,
    NavToDoorOpeningTaskConfig,
)

from chain_data.rooms import room_words


class NavDoorPickTaskConfig(NavToDoorOpeningTaskConfig):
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
        super().__init__(env, exp_config)
        self.chain_door_opened = False  # set by the chain expert once the door is verified open

    def refresh_door_opening_side(self) -> None:
        """policy.door_side_from_reset: LRL's refresh at the door handoff calls check_if_use_flip_side_handle,
        which builds the handle target with the current flag and answers "flip relative to it", and stores the
        answer as the absolute flag. A flag set True at task creation therefore turns the gripper to the far
        side of the leaf. Upstream (OpeningTask) resets the flag to False before the check; same here.
        """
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
        task_objects = super().get_task_objects(batch_index)
        self.deduplicate_task_objects_name(self.config.task_config, "pickup_obj_name", task_objects, "pickup_obj")
        return task_objects

    def object_expression(self) -> str:
        expressions = self.config.task_config.referral_expressions or {}
        return expressions.get("pickup_obj_name") or "object"

    def get_task_description(self) -> str:
        room = room_words(self.config.task_config.pick_room_type)
        return f"Open the door to the {room} and pick up the {self.object_expression()}"

    def door_open_now(self) -> bool:
        return DoorOpeningTask.judge_success(self)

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
        door_opened = self.chain_door_opened or self.door_open_now()
        return bool(door_opened and self.object_lifted())

    def get_info(self) -> list[dict[str, Any]]:
        info = super().get_info()
        door_now = self.door_open_now()
        lifted = self.object_lifted()
        for entry in info:
            entry.update(chain_door_opened=bool(self.chain_door_opened or door_now), object_lifted=lifted)
        return info

    def get_obs_scene(self) -> dict:
        obs_scene = super().get_obs_scene()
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
            chain_template="navigate>open_door>navigate>pick",
        )
        return obs_scene
