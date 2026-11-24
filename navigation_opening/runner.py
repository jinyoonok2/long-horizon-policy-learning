"""Fixed-coordinator development runner; no dataset generation or job submission."""

from dataclasses import asdict
import json
import random
import subprocess
from pathlib import Path
import time

from .contracts import Mission, Skill
from .coordinator import Coordinator, Limits
from .missions import digest, load, save
from .planners import FixedPlanner


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def drive(task, observation, case, navigator, opener, *, limits=Limits(), event_sink=None, recorder=None):
    """Drive an initialized task. No reset is permitted inside this loop."""
    from .native import FrameworkStateMonitor
    monitor = FrameworkStateMonitor(task, case["target"], case["approach_pose"])
    coordinator = Coordinator(Mission(case["instruction"], case["target"]), FixedPlanner(),
                              {Skill.NAVIGATE: navigator, Skill.OPEN: opener}, limits=limits,
                              allowed_evidence_sources=(monitor.source,))
    navigation_actions = opening_actions = 0
    previous_events = 0
    # Every iteration either consumes a physical action or a bounded planner decision.
    for frame_index in range(limits.total_actions + limits.decisions + 1):
        frame = monitor.frame(observation)
        action = coordinator.tick(frame)
        record = dict(frame=frame_index, sim_time=float(task.env.mj_datas[0].time),
                      evidence=asdict(frame.evidence), score=monitor.score(),
                      events=coordinator.events[previous_events:], action=plain(action),
                      active_skill=coordinator.active.value if coordinator.active else None)
        previous_events = len(coordinator.events)
        if event_sink:
            event_sink(record)
        if coordinator.status != "running":
            break
        if action is None:
            continue
        if isinstance(action, dict) and action.get("done", False):
            raise RuntimeError("An executor tried to terminate the shared native task")
        navigation_actions += coordinator.active == Skill.NAVIGATE
        opening_actions += coordinator.active == Skill.OPEN
        observations, reward, terminated, truncated, info = task.step(action)
        observation = observations[0]
        if recorder:
            recorder.transition(action, coordinator.active.value, reward, terminated, truncated,
                                info, observation, task, monitor.score())
        if any(terminated) or any(truncated):
            # Consume the final observation so success on the last budgeted action
            # is not lost; never execute another action after native termination.
            final_frame = monitor.frame(observation)
            if coordinator.active == Skill.OPEN and final_frame.evidence.door_open:
                coordinator.tick(final_frame)
            if coordinator.status == "running":
                coordinator._finish("failed", "Native task ended before mission verification")
            break
    else:
        raise RuntimeError("Coordinator exceeded bounded runner iterations")
    score = monitor.score()
    return dict(status=coordinator.status, monitor_profile="framework_state", observation_only=False,
                full_chain_success=bool(coordinator.status == "succeeded" and navigation_actions > 0
                                        and opening_actions > 0 and score["native_opening_success"]),
                navigation_actions=int(navigation_actions), opening_actions=int(opening_actions),
                physical_actions=coordinator.actions, decisions=coordinator.decisions,
                score=score, events=coordinator.events, handoffs=getattr(opener, "handoffs", []))


def run(case_path, output, *, checkpoint=None, preflight=False, limits=Limits(), high_level_planner=None):
    from .native import AStarExecutor, MolmoBotExecutor, base_xyyaw, load_native_task
    import numpy as np

    case, episode_path = load(case_path)
    root = Path(__file__).resolve().parents[1]
    for folder, key in (("MolmoBot", "molmobot_commit"), ("molmospaces", "molmospaces_commit")):
        actual = subprocess.check_output(["git", "-C", str(root/folder), "rev-parse", "HEAD"], text=True).strip()
        if actual != case["upstream"][key]:
            raise ValueError(f"Pinned upstream changed: {folder}")
    if not preflight:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Live MolmoBot execution requires a GPU allocation; preflight loads no model")
        if checkpoint is None or not (Path(checkpoint)/"model.pt").is_file():
            raise ValueError("Provide the original local MolmoBot checkpoint directory containing model.pt")
        torch.manual_seed(case["seed"])
        from .native import select_allocated_egl_device
        device = select_allocated_egl_device()
    random.seed(case["seed"])
    np.random.seed(case["seed"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(case_path=str(Path(case_path).resolve()), case_sha256=digest(case_path),
                   mode="preflight" if preflight else "hierarchical_planner" if high_level_planner is not None else "fixed_coordinator", limits=asdict(limits),
                   monitor_profile="framework_state", observation_only=False, llm_called=False,
                   checkpoint=str(Path(checkpoint).resolve()) if checkpoint else None,
                   source_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")})
    if high_level_planner is not None:
        receipt.update(high_level_planner=high_level_planner.profile,
                       planned_model_backend=high_level_planner.model_called,
                       hierarchy_source_sha256={p.name:digest(p) for p in (Path(__file__).parent/"hierarchy").glob("*.py")})
    if not preflight:
        receipt["checkpoint_weight_sha256"] = digest(Path(checkpoint)/"model.pt")
        receipt["allocated_device"] = device
    save(output/"receipt.json", receipt)
    save(output/"status.json", dict(state="running"))
    sampler = recorder = None
    started = time.monotonic()
    try:
        sampler, task, observation = load_native_task(case, episode_path, output, limits.total_actions)
        receipt["native_runtime"] = dict(
            control_modes=dict(task.config.robot_config.command_mode),
            policy_dt_ms=task.config.policy_dt_ms, ctrl_dt_ms=task.config.ctrl_dt_ms,
            sim_dt_ms=task.config.sim_dt_ms, model_path=str(task.env.current_model_path),
            initial_base=base_xyyaw(task).tolist())
        save(output/"receipt.json", plain(receipt))
        if not preflight:
            from .recording import TrajectoryRecorder
            from .native import FrameworkStateMonitor
            recorder = TrajectoryRecorder(output/"trajectory.h5", receipt)
            recorder.observation(observation, task,
                FrameworkStateMonitor(task, case["target"], case["approach_pose"]).score())
        plan = None
        if "navigation_plan" in case:
            plan = json.loads((Path(case_path).resolve().parent/case["navigation_plan"]["path"]).read_text())
            if task.get_door_open_percentage() > .02 or task.env.check_robot_collision_in_current_pose():
                raise ValueError("Frozen farther start has an open target or live robot collision")
        navigator = AStarExecutor(task, case["target"], case["approach_pose"],
                                 planned_path=plan["waypoints"] if plan else None,
                                 align_before_translation=bool(plan))
        if preflight:
            navigator.activate(case["target"])
            result = dict(status="preflight_complete", model_loaded=False, physical_actions=0,
                          initial_base=base_xyyaw(task).tolist(), astar_waypoints=navigator.path.tolist(),
                          monitor_profile="framework_state", observation_only=False,
                          task_success_measured=False, task_reset_count=1)
        else:
            opener = MolmoBotExecutor(task, case["target"], checkpoint, case["seed"])
            with (output/"events.jsonl").open("x") as stream:
                def record(value):
                    stream.write(json.dumps(value, allow_nan=False)+"\n")
                    stream.flush()
                if high_level_planner is None:
                    result = drive(task, observation, case, navigator, opener, limits=limits,
                                   event_sink=record, recorder=recorder)
                else:
                    from .hierarchy.adapters import drive_with_executors
                    from .hierarchy.runtime import Limits as HierarchyLimits
                    def transition(action, spec, reward, terminated, truncated, info, obs):
                        recorder.transition(action,spec.kind,reward,terminated,truncated,info,obs,task,
                            FrameworkStateMonitor(task,case["target"],case["approach_pose"]).score(),stage_id=spec.id)
                    result, _ = drive_with_executors(task,observation,case,navigator,opener,high_level_planner,
                        limits=HierarchyLimits(total_actions=limits.total_actions,decisions=limits.decisions,
                                               attempts_per_step=limits.attempts_per_skill,history_frames=limits.history_frames),
                        navigation_budget=limits.navigation_steps,opening_budget=limits.opening_steps,
                        event_sink=record,on_transition=transition)
            if high_level_planner is not None:
                receipt["high_level_calls"] = getattr(high_level_planner,"calls",result["decisions"])
                receipt["llm_called"] = bool(high_level_planner.model_called and receipt["high_level_calls"])
                backend = getattr(high_level_planner,"generate",None)
                if hasattr(backend,"config"):
                    receipt["high_level_backend"] = asdict(backend.config)
                    receipt["high_level_response"] = backend.last_response
                save(output/"receipt.json",plain(receipt))
            result["task_reset_count"] = 1
            result["trajectory"] = dict(path="trajectory.h5", transitions=recorder.count,
                                        observations=recorder.count+1, image_codec="lossless_png")
        result["elapsed_seconds"] = time.monotonic()-started
        save(output/"result.json", result)
        save(output/"status.json", dict(state="complete", result_status=result["status"]))
        if recorder:
            recorder.close(result=result)
        return result
    except BaseException as exc:
        if recorder:
            recorder.close(error=f"{type(exc).__name__}: {exc}")
        save(output/"status.json", dict(state="execution_error", error_type=type(exc).__name__, error=str(exc)))
        raise
    finally:
        if sampler is not None:
            sampler.close()
