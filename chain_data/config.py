"""Experiment config for navigate -> open door -> navigate -> pick chains (decision 6).

Starts from LRL's balanced nav-to-door config (handoff 1.25 m, alignment target 1.1 m,
no target grounding), adds the pick target, MolmoSpaces' RBY1 cuRobo pick expert, and a
head depth camera (decision 7). Robot, door expert, pick expert and MolmoBot's cameras are
unchanged.
"""
from pathlib import Path

from pydantic import Field

from molmo_spaces.configs.camera_configs import MjcfCameraConfig, RBY1GoProD455CameraSystem
from molmo_spaces.configs.policy_configs import CuroboPickAndPlacePlannerPolicyConfig
from molmo_spaces.data_generation.config.object_manipulation_datagen_configs import RBY1PickDataGenConfig
from molmo_spaces.data_generation.config_registry import register_config

from lrl_molmospaces_extensions.configs.door_opening import RBY1NavDoorOpeningBalancedSweepBaseConfig
from lrl_molmospaces_extensions.configs.policy_configs import NavThenDoorOpeningPolicyConfig

from chain_data.policy import ChainNavPolicy, ChainPolicy
from chain_data.sampler import NavDoorPickTaskSampler, NavDoorPickTaskSamplerConfig
from chain_data.task import NavDoorPickTask, NavDoorPickTaskConfig

# Added head depth camera: a D455-like RGB-D camera on MolmoBot's head mount (58 deg vertical
# field of view, the same model as the wrist cameras), with its own small mounting noise.
HEAD_DEPTH_CAMERA = MjcfCameraConfig(
    name="head_depth_camera",
    mjcf_name="head_camera",
    robot_namespace="robot_0/",
    fov=58.0,
    fov_noise_degrees=(-2.0, 2.0),
    pos_noise_range=((-0.01, -0.01, -0.01), (0.01, 0.01, 0.01)),
    orientation_noise_degrees=(2.0, 2.0, 2.0),
    record_depth=True,
)


class RBY1HeadDepthCameraSystem(RBY1GoProD455CameraSystem):
    cameras: list = list(RBY1GoProD455CameraSystem().cameras) + [HEAD_DEPTH_CAMERA]


class ChainPolicyConfig(NavThenDoorOpeningPolicyConfig):
    pick_policy_config: CuroboPickAndPlacePlannerPolicyConfig | None = None
    retract_max_step_rad: float = 0.08
    retract_tolerance_rad: float = 0.05
    retract_max_steps: int = 80
    nav_object_fallback_max_distance_m: float = 1.0
    approach_step_m: float = 0.08
    approach_step_rad: float = 0.15
    approach_tolerance_m: float = 0.03
    approach_tolerance_rad: float = 0.05
    approach_relaxed_m: float = 0.15
    approach_relaxed_rad: float = 0.2
    approach_max_steps: int = 60
    approach_turn_first_rad: float = 0.2  # larger yaw error: rotate in place before translating
    pre_approach_offsets_m: tuple[float, ...] = (0.35, 0.25, 0.15)  # first free one is the A* goal
    door_max_steps: int = 1000  # cap on door-opening steps (expert recovery loops)
    waypoint_tolerance_base: float | None = 0.06  # x, y [m] and yaw [rad]; None = experts' 0.0275
    waypoint_tolerance_joint: float = 0.05  # torso and arm joints [rad]
    block_door_leaf: bool = True  # opened leaf as A* obstacle for the second navigation
    door_leaf_clearance_m: float = 0.25  # below the 0.35 m safety radius: partly open doors stay passable
    door_leaf_extra_m: float = 0.08  # handle to far edge of the leaf

    def model_post_init(self, __context) -> None:
        if self.policy_cls is None:
            self.policy_cls = ChainPolicy
        super().model_post_init(__context)


@register_config("NavDoorPickChainConfig")
class NavDoorPickChainConfig(RBY1NavDoorOpeningBalancedSweepBaseConfig):
    task_type: str = "nav_door_pick"
    task_horizon: int = 2400
    filter_for_successful_trajectories: bool = False  # pilot keeps failures for per-stage statistics
    seed: int | None = 0
    output_dir: Path = Path("/tmp/nav_door_pick_unset")
    camera_config: RBY1HeadDepthCameraSystem = Field(default_factory=RBY1HeadDepthCameraSystem)
    policy_config: ChainPolicyConfig | None = None
    task_sampler_config: NavDoorPickTaskSamplerConfig = NavDoorPickTaskSamplerConfig(
        task_sampler_class=NavDoorPickTaskSampler, samples_per_house=2)
    task_config: NavDoorPickTaskConfig = NavDoorPickTaskConfig(task_cls=NavDoorPickTask)

    def _init_policy_config(self) -> ChainPolicyConfig:
        door = super()._init_policy_config()
        door.nav_policy_config.policy_cls = ChainNavPolicy
        pick = RBY1PickDataGenConfig._init_policy_config(self)
        pick.server_urls = []  # local cuRobo on the job's GPU
        fields = {k: getattr(door, k) for k in type(door).model_fields if k != "policy_cls"}
        return ChainPolicyConfig(**fields, pick_policy_config=pick)

    def model_post_init(self, __context) -> None:
        super().model_post_init(__context)
        sampler = self.task_sampler_config
        self.task_config.task_cls = NavDoorPickTask
        sampler.task_sampler_class = NavDoorPickTaskSampler
        sampler.target_grounding_mode = "none"
        sampler.enumerate_all_doors = False
        sampler.base_pose_sampling_radius_range = (2.0, 6.0)
        sampler.robot_safety_radius = 0.35
        sampler.max_robot_placement_attempts = 35
        sampler.max_total_attempts_multiplier = 3
        sampler.check_robot_placement_visibility = False
        sampler.samples_per_house = 2

    @property
    def tag(self) -> str:
        return "nav_door_pick_chain"
