"""One native environment with absolute source controllers and audited stepping."""

from pathlib import Path
import numpy as np

from ..native import assert_same_physics, base_xyyaw, physics_identity


def load(episode, source_config, output, *, horizon=2000,
         diagnostic_source_initialization=False,diagnostic_native_yaw=False,diagnostic_initial_qvel=None,
         diagnostic_training_door_physics=False,door_physics_profile="native_json_scene_defaults"):
    if diagnostic_training_door_physics:door_physics_profile="native_datagen_seeded_door_joints_v1"
    if door_physics_profile not in ("native_json_scene_defaults","native_datagen_seeded_door_joints_v1"):
        raise ValueError("Unknown recorded-replay door physics profile")
    if diagnostic_native_yaw and not diagnostic_source_initialization:
        raise ValueError("Native-yaw comparison is restricted to the source-initialization diagnostic")
    Path(output).mkdir(parents=True, exist_ok=False)
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
    from molmo_spaces.policy.dummy_policy import DummyPolicy
    from molmo_spaces.tasks.task import BaseMujocoTask
    from molmo_spaces.configs.robot_configs import ActionNoiseConfig
    from olmo.eval.configure_molmo_spaces import RBY1RecordedTrajectoryEvalConfig
    spec = EpisodeSpec.model_validate(episode)
    cfg = RBY1RecordedTrajectoryEvalConfig()
    cfg.seed = int(spec.seed)
    cfg.task_horizon, cfg.terminate_upon_success = horizon, False
    cfg.num_workers, cfg.use_wandb, cfg.output_dir = 1, False, Path(output)
    cfg.scene_dataset, cfg.data_split = spec.scene_dataset, spec.data_split
    cfg.task_sampler_config.house_inds = [spec.house_index]
    for name in ("randomize_lighting", "randomize_textures", "randomize_dynamics"):
        setattr(cfg.task_sampler_config, name, False)
    if door_physics_profile=="native_datagen_seeded_door_joints_v1":
        # Separate experiment: the release does not preserve the original
        # randomized joint parameters. This invokes the current native data
        # generator's hook with the frozen seed; it is not historical recovery.
        from molmo_spaces.configs.task_sampler_configs import DoorOpeningTaskSamplerConfig
        values=cfg.task_sampler_config.model_dump()
        values['enable_door_joint_randomization']=True
        cfg.task_sampler_config=DoorOpeningTaskSamplerConfig(**values)
    robot = source_config["robot_config"]
    for group, mode in robot["command_mode"].items():
        if cfg.robot_config.command_mode.get(group) != mode:
            raise ValueError(f"Source command mode mismatch: {group}")
    if Path(robot["robot_xml_path"]).name != Path(cfg.robot_config.robot_xml_path).name:
        raise ValueError("Source robot XML differs from native recorded-action robot")
    for name in ("gravcomp", "K_stiffness", "K_damping", "use_holo_base"):
        if name in robot:
            setattr(cfg.robot_config, name, robot[name])
    cfg.robot_config.action_noise_config = ActionNoiseConfig(**dict(robot["action_noise_config"], enabled=False))
    sampler = JsonEvalTaskSampler(cfg, spec)
    try:
        task = sampler.sample_task(house_index=spec.house_index)
        if task is None:
            raise RuntimeError("Native source sampler returned no task")
        from .yaw import install
        from .reference import feasible_posture
        native_robot=task.env.robots[0]
        adapter=None if diagnostic_native_yaw else install(task.env,native_robot)
        requested=spec.robot.init_qpos
        projected,changes=feasible_posture(task,requested)
        # This is declared episode initialization, before the first recorded
        # observation. No corresponding pose write occurs at any skill handoff.
        if diagnostic_source_initialization:
            native_robot.set_joint_pos(requested)
        elif changes:
            native_robot.set_joint_pos({k:projected[k] for k in changes})
        if diagnostic_initial_qvel is not None:
            if not diagnostic_source_initialization:
                raise ValueError("Recorded initial velocities are restricted to the source diagnostic")
            for name,values in diagnostic_initial_qvel.items():
                native_robot.robot_view.get_move_group(name).joint_vel=np.asarray(values,dtype=float)
        if changes or diagnostic_source_initialization:
            import mujoco
            mujoco.mj_forward(task.env.mj_model,task.env.mj_datas[0])
        for controller in native_robot.controllers.values():
            controller.reset()
        from .physics_receipt import door_mechanics
        task.replay_initialization_audit=dict(
            door_mechanics=door_mechanics(task),
            physics_profile=door_physics_profile,
            historical_door_joint_parameters_recovered=False,
            initialization_mode="diagnostic_raw_recorded" if diagnostic_source_initialization else "feasible",
            finger_projection={} if diagnostic_source_initialization else changes,
            diagnostic_out_of_limit_source_coordinates=changes if diagnostic_source_initialization else {},
            recorded_initial_velocities_restored=diagnostic_initial_qvel is not None,
            yaw_adapter=adapter.receipt if adapter else dict(adapter="native_with_state_write_audit",direct_qpos_writes="forbidden_by_audit"))
        BaseMujocoTask.register_policy(task, DummyPolicy(cfg, task))
        observation, _ = task.reset()
        if task.judge_success():
            raise ValueError("Source target is already open")
        if not np.allclose(base_xyyaw(task)[:2], spec.task["robot_base_pose"][:2], atol=1e-5):
            raise ValueError("Native initialization differs from frozen source placement")
        # Native base controls can write qpos on a yaw-branch crossing. Reject
        # any such write rather than counting a teleport as physical execution.
        native_robot = task.env.robots[0]
        for name in ("update_control", "compute_control"):
            original = getattr(native_robot, name)
            def audited(*args, original=original, name=name, **kwargs):
                data = task.env.mj_datas[0]
                qpos, qvel = data.qpos.copy(), data.qvel.copy()
                value = original(*args, **kwargs)
                if not np.array_equal(qpos, data.qpos) or not np.array_equal(qvel, data.qvel):
                    raise RuntimeError(f"Native {name} changed state without physics stepping")
                return value
            setattr(native_robot, name, audited)
        return sampler, task, observation[0]
    except BaseException:
        sampler.close()
        raise


def nonmutating(task, callback):
    before = physics_identity(task)
    result = callback()
    assert_same_physics(before, physics_identity(task))
    return result
