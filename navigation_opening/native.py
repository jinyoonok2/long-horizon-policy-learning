"""Native A* path planning and MolmoBot execution on one live RB-Y1 task.

The initial framework-state monitor is explicitly privileged. It is an
integration baseline, not the proposed observation-only VLM monitor.
"""

from pathlib import Path
import math
import os
import ctypes
import numpy as np
from .contracts import Evidence, Frame


def select_allocated_egl_device():
    """Map the one Slurm-visible CUDA device to its EGL enumeration index."""
    import torch
    from mujoco.egl import egl_ext as EGL
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Collection requires exactly one CUDA-visible allocated GPU")
    address = EGL.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
    if not address:
        raise RuntimeError("EGL cannot query its CUDA device ordinal")
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_ssize_t))(address)
    matches = []
    for index, device in enumerate(EGL.eglQueryDevicesEXT()):
        ordinal = ctypes.c_ssize_t()
        if query(ctypes.cast(device, ctypes.c_void_p), 0x323A, ctypes.byref(ordinal)):
            if ordinal.value == torch.cuda.current_device():
                matches.append(index)
    if len(matches) != 1:
        raise RuntimeError(f"Ambiguous EGL/CUDA device mapping: {matches}")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(matches[0])
    return dict(cuda_device=torch.cuda.current_device(), egl_device=matches[0],
                name=torch.cuda.get_device_name(), total_memory=torch.cuda.get_device_properties(0).total_memory)


def angle_delta(target, current):
    return math.atan2(math.sin(target-current), math.cos(target-current))


def base_xyyaw(task):
    pose = task.env.robots[0].robot_view.base.pose
    return np.array([pose[0, 3], pose[1, 3], math.atan2(pose[1, 0], pose[0, 0])])


def relative_base_action(current, target, max_translation=.05, max_yaw=.1):
    current, target = np.asarray(current, dtype=float), np.asarray(target, dtype=float)
    if current.shape != (3,) or target.shape != (3,) or not np.isfinite([current, target]).all():
        raise ValueError("Finite planar base poses required")
    delta = target-current
    delta[2] = angle_delta(target[2], current[2])
    norm = np.linalg.norm(delta[:2])
    if norm > max_translation:
        delta[:2] *= max_translation/norm
    delta[2] = np.clip(delta[2], -max_yaw, max_yaw)
    # RB-Y1 holo base x/y joints are world-frame coordinates, not body-frame velocities.
    return {"base": delta}


def validate_controls(task):
    expected = {"base": "holo_joint_rel_planar_position", "left_arm": "joint_rel_position",
                "right_arm": "joint_rel_position", "torso": "height"}
    modes = task.config.robot_config.command_mode
    for group, mode in expected.items():
        resolved = modes.get(group, modes.get("arm") if group.endswith("_arm") else None)
        if resolved != mode:
            raise ValueError(f"Unsupported native command mode for {group}: {resolved}")
    if modes.get("head") is not None:
        raise ValueError("RB-Y1 head actuation must remain disabled")
    for group in ("left_gripper", "right_gripper"):
        if modes.get(group, modes.get("gripper")) != "joint_position":
            raise ValueError(f"Expected absolute gripper command mode: {group}")


class AStarExecutor:
    def __init__(self, task, target, approach, *, planner=None, planned_path=None,
                 align_before_translation=False):
        self.task, self.target = task, target
        self.approach = np.asarray(approach, dtype=float)
        self.planned_path = planned_path
        self.align_before_translation = align_before_translation
        if planner is None and planned_path is None:
            # Import config package first: the pinned package otherwise has a
            # configs -> policy_configs -> astar_planner circular import.
            from molmo_spaces.configs.policy_configs import AStarNavToObjPolicyConfig
            from molmo_spaces.planner.astar_planner import AStarPlanner
            from molmo_spaces.utils.scene_maps import ProcTHORMap, iTHORMap
            planner = AStarPlanner(AStarNavToObjPolicyConfig().planner_config,
                                   str(task.env.current_model_path))
            # Use the same explicit EGL device as CPUMujocoEnv. The pinned
            # planner leaves this unspecified and its CPU fallback assumes macOS.
            # This also permits CPU llvmpipe EGL preflight on Linux.
            path = str(task.env.current_model_path)
            if "ithor" in path:
                map_cls = iTHORMap
            elif "procthor" in path or "holodeck" in path:
                map_cls = ProcTHORMap
            else:
                raise ValueError(f"Unsupported native map family: {path}")
            planner._map = map_cls.from_mj_model_path(
                model_path=path, agent_radius=planner.config.agent_radius,
                px_per_m=planner.config.px_per_m,
                device_id=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")))
        self.planner = planner
        self.path = None
        self.waypoint = 0

    def activate(self, target):
        if target != self.target:
            raise ValueError("Navigation target changed")
        view = self.task.env.robots[0].robot_view
        xyz = np.r_[self.approach[:2], 0.]
        path = self.planned_path if self.planned_path is not None else self.planner.motion_plan(xyz, view)
        if path is None:
            raise RuntimeError("Native A* found no path")
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 2 or not len(path) or not np.isfinite(path).all():
            raise RuntimeError("Native A* returned an invalid path")
        if np.linalg.norm(path[0]-base_xyyaw(self.task)[:2]) > .15:
            raise RuntimeError("Native A* snapped too far from the requested navigation start")
        if np.linalg.norm(path[-1]-self.approach[:2]) > .15:
            raise RuntimeError("Native A* snapped too far from the requested approach pose")
        self.path, self.waypoint = path, 0

    def action(self, observation):
        if self.path is None:
            raise RuntimeError("Navigation was not activated")
        current = base_xyyaw(self.task)
        if self.align_before_translation and abs(angle_delta(self.approach[2], current[2])) > .05:
            return relative_base_action(current, np.r_[current[:2], self.approach[2]])
        while self.waypoint < len(self.path) and np.linalg.norm(current[:2]-self.path[self.waypoint]) < .06:
            self.waypoint += 1
        target = self.approach.copy()
        if self.waypoint < len(self.path):
            target[:2] = self.path[self.waypoint]
        # Only base is commanded. Native RBY1.update_control holds omitted groups stationary.
        return relative_base_action(current, target)


def physics_identity(task):
    data = task.env.mj_datas[0]
    return (float(data.time), data.qpos.copy(), data.qvel.copy(), data.ctrl.copy())


def assert_same_physics(before, after):
    if before[0] != after[0] or any(not np.array_equal(a, b) for a, b in zip(before[1:], after[1:])):
        raise RuntimeError("Policy activation changed live physics at handoff")


class MolmoBotExecutor:
    def __init__(self, task, target, checkpoint, seed):
        self.task, self.target, self.seed = task, target, seed
        self.checkpoint = Path(checkpoint)
        self.policy = None
        self.handoffs = []

    def activate(self, target):
        if target != self.target:
            raise ValueError("Opening target changed")
        before = physics_identity(self.task)
        if self.policy is None:
            self.task.config.policy_config.checkpoint_path = str(self.checkpoint)
            self.policy = self.task.config.policy_config.policy_cls(self.task.config, self.task)
        self.policy.action_generator_seed = self.seed
        self.policy.reset()
        if hasattr(self.task, "_registered_policy"):
            # DoorOpeningTask.register_policy calls task.reset(). Attach using
            # the base implementation to preserve the actual reached state.
            from molmo_spaces.tasks.task import BaseMujocoTask
            BaseMujocoTask.register_policy(self.task, self.policy)
        assert_same_physics(before, physics_identity(self.task))
        self.handoffs.append(dict(sim_time=before[0], qpos=before[1].tolist(),
                                 qvel=before[2].tolist(), physics_preserved=True))

    def action(self, observation):
        if self.policy is None:
            raise RuntimeError("Opening was not activated")
        # Native preprocessing captures its initial reference/points from this reached frame.
        return self.policy.get_action(observation)


class FrameworkStateMonitor:
    source = "framework_state"

    def __init__(self, task, target, approach):
        self.task, self.target = task, target
        self.approach = np.asarray(approach, dtype=float)

    def frame(self, observation):
        actual = self.task.config.task_config.door_body_name
        if actual != self.target:
            raise ValueError("Live task changed mission target")
        pose = base_xyyaw(self.task)
        ready = (np.linalg.norm(pose[:2]-self.approach[:2]) <= .08 and
                 abs(angle_delta(self.approach[2], pose[2])) <= .12)
        opened = bool(self.task.judge_success())
        return Frame(observation, Evidence(bool(ready), opened, self.source),
                     {key: observation[key] for key in ("head_camera",) if key in observation})

    def score(self):
        return dict(target=self.target, native_opening_success=bool(self.task.judge_success()),
                    opening_fraction=float(self.task.get_door_open_percentage()))


def load_native_task(case, episode_path, output, horizon):
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
    from molmo_spaces.policy.dummy_policy import DummyPolicy
    from molmo_spaces.tasks.task import BaseMujocoTask
    from olmo.eval.configure_molmo_spaces import MolmoBotRBY1DoorPlusOpenEvalConfig
    spec = EpisodeSpec.model_validate_json(Path(episode_path).read_text())
    config = MolmoBotRBY1DoorPlusOpenEvalConfig()
    config.seed = case["seed"]
    config.task_horizon = horizon
    config.terminate_upon_success = False
    config.num_workers, config.use_wandb, config.output_dir = 1, False, Path(output)
    config.scene_dataset, config.data_split = spec.scene_dataset, spec.data_split
    config.task_sampler_config.house_inds = [spec.house_index]
    for name in ("randomize_lighting", "randomize_textures", "randomize_dynamics"):
        setattr(config.task_sampler_config, name, False)
    sampler = JsonEvalTaskSampler(config, spec)
    try:
        task = sampler.sample_task(house_index=spec.house_index)
        if task is None:
            raise RuntimeError("Native sampler did not create the episode")
        validate_controls(task)
        # The door-task override resets implicitly; the base method only attaches.
        BaseMujocoTask.register_policy(task, DummyPolicy(config, task))
        observation, _ = task.reset()  # exactly one task reset, before navigation
        if not np.allclose(base_xyyaw(task), case["navigation_start"], atol=1e-5):
            raise RuntimeError("Native initialization differs from the frozen navigation start")
        if task.judge_success():
            raise ValueError("Development mission is already open at initialization")
        return sampler, task, observation[0]
    except BaseException:
        sampler.close()
        raise
