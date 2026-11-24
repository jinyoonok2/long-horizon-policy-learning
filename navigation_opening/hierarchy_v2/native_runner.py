"""One native episode, fixed-cadence Qwen supervision and post-run scoring."""
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess
import time
import numpy as np
from ..missions import digest,load,save
from ..native import load_native_task,select_allocated_egl_device
from ..recording import TrajectoryRecorder
from ..runner import plain
from ..sequences.environment import nonmutating
from .adapters import native_factories
from .contracts import Goal,Limits,StepResult
from .evaluation import score
from .runtime import run


def run_native(case_path,checkpoint,output,supervisor,*,target_description,limits=Limits(),record=True):
    import torch
    case,episode_path=load(case_path)
    checkpoint=Path(checkpoint).resolve();output=Path(output).resolve()
    if not (checkpoint/"model.pt").is_file():raise ValueError("Original native MolmoBot checkpoint required")
    root=Path(__file__).resolve().parents[2]
    for name,key in [("MolmoBot","molmobot_commit"),("molmospaces","molmospaces_commit")]:
        actual=subprocess.check_output(["git","-C",str(root/name),"rev-parse","HEAD"],text=True).strip()
        if actual!=case["upstream"][key]:raise ValueError("Pinned native dependency changed")
    random.seed(case["seed"]);np.random.seed(case["seed"]);torch.manual_seed(case["seed"])
    device=select_allocated_egl_device()
    output.mkdir(parents=True,exist_ok=False)
    receipt=dict(architecture="hierarchy_v2",schema="supervisor_v2_decision",case_path=str(Path(case_path).resolve()),
        case_sha256=digest(case_path),checkpoint=str(checkpoint),checkpoint_weight_sha256=digest(checkpoint/"model.pt"),
        limits=asdict(limits),supervisor_profile=supervisor.profile,model_called=supervisor.model_called,
        completion_control="qwen_fixed_cadence",whole_system_observation_only=False,
        navigation_information="existing map/pose-assisted A* baseline",opening_information="native MolmoBot input contract",
        safety_information="framework collision abort only; never phase selection",
        evaluation_information="ground-truth success scored only after the supervision loop returns",
        target_description=target_description,device=device,
        source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
    save(output/"receipt.json",receipt);save(output/"status.json",dict(state="loading_native_task"))
    sampler=recorder=None;started=time.perf_counter()
    try:
        # One extra horizon step leaves room for a model finish decision after
        # the final allowed action. Native success must never auto-terminate.
        sampler,task,observation=load_native_task(case,episode_path,output,limits.total_actions+1)
        if task.config.terminate_upon_success:
            raise ValueError("V2 requires native auto-termination on success to be disabled")
        route=None
        if "navigation_plan" in case:
            route=json.loads((Path(case_path).resolve().parent/case["navigation_plan"]["path"]).read_text())
        if record:
            recorder=TrajectoryRecorder(output/"trajectory.h5",receipt)
            recorder.observation(observation,task,{})
        with (output/"events.jsonl").open("x") as stream:
            def event(value):
                stream.write(json.dumps(plain(value),allow_nan=False)+"\n");stream.flush()
            def advance(action,skill):
                observations,reward,terminated,truncated,info=task.step(action)
                observed=observations[0]
                if recorder:
                    # Raw reward/info/physics stay in the recorder. No score or
                    # completion signal enters the v2 runtime/model packet.
                    recorder.transition(action,skill,reward,terminated,truncated,info,observed,task,{},stage_id=skill)
                return StepResult(observed,bool(any(terminated)),bool(any(truncated)))
            save(output/"status.json",dict(state="running",completion_control="qwen_fixed_cadence"))
            result=run(Goal(case["instruction"],target_description),observation,supervisor,
                native_factories(task,case,checkpoint,route),advance,limits=limits,
                guard=lambda callback:nonmutating(task,callback),
                safety_abort=lambda:bool(task.env.check_robot_collision_in_current_pose()),event_sink=event)
        # This is the only semantic scorer in the runner, after model control
        # has stopped. Its values cannot request a phase change or another query.
        result["evaluation"]=score(result,bool(task.judge_success()),float(task.get_door_open_percentage()))
        result.update(elapsed_seconds=time.perf_counter()-started,task_reset_count=1,
            recorded_opening_replay=False,low_level_profile="native_molmobot_relative",
            whole_system_observation_only=False,supervisor_inputs="RGB/joints, public goal and issued-command history")
        save(output/"result.json",result)
        save(output/"status.json",dict(state="complete",control_status=result["status"],
            end_to_end_success=result["evaluation"]["end_to_end_success"]))
        if recorder:recorder.close(result=result)
        return result
    except BaseException as error:
        if recorder:recorder.close(error=f"{type(error).__name__}: {error}")
        save(output/"status.json",dict(state="execution_error",error_type=type(error).__name__,error=str(error)))
        raise
    finally:
        if sampler is not None:sampler.close()
