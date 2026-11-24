"""Prepare and time paired source-replay / continuous navigation-replay cases."""

from dataclasses import asdict,replace
import json
import math
from pathlib import Path
import time
import shutil

import numpy as np

from . import environment
from .controls import AlignmentLimits, alignment
from .core import Step, run_sequence
from .skills import factories
from .source import read
from .reference import feasible_posture,snapshot,episode_with_posture
from ..missions import digest, load as load_case, prepare, save, source_approach_pose
from ..native import AStarExecutor, base_xyyaw, physics_identity, assert_same_physics
from ..recording import TrajectoryRecorder
from ..runner import plain
from ..source_episodes import export
from ..start_sampling import (SamplingLimits, block_boxes, choose, collision_probe,
                              live_door_boxes, preview, route_record)
from ..start_sampling import pose_probes


def matched_start(task,baseline):
    """Reuse earlier accepted starts without selecting on opening outcomes."""
    folder=Path(baseline["directory"])
    audit_path=folder/"candidate_audit.json"
    if digest(audit_path)!=baseline["audit_sha256"]:
        raise ValueError("Baseline navigation audit changed")
    audit=json.loads(audit_path.read_text())
    if baseline.get("case_sha256") is None:
        if audit["state"]!="no_valid_start":
            raise ValueError("Baseline has neither a valid route nor a geometry exclusion")
        return None,dict(audit,comparison="preserved_baseline_geometry_exclusion_not_resampled")
    if (digest(folder/"mission/case.json")!=baseline["case_sha256"] or
        digest(folder/"mission/route.json")!=baseline["route_sha256"]):
        raise ValueError("Baseline navigation route changed")
    case,_=load_case(folder/"mission/case.json")
    route=json.loads((folder/"mission/route.json").read_text())
    choice={k:route[k] for k in ("navigation_start","waypoints","path_length_m","straight_line_m","checked_poses")}
    free=collision_probe(task)
    checked=0
    for pose in pose_probes(np.asarray(choice["waypoints"]),choice["navigation_start"][2],
                           case["approach_pose"][2],SamplingLimits(**route["limits"])):
        checked+=1
        if not free(pose):
            return None,dict(state="no_valid_start",reason="matched_route_not_clear_with_feasible_posture",
                             collision_pose=pose.tolist(),checked_poses=checked)
    return choice,dict(state="geometry_checked",comparison="same_baseline_start_and_waypoints",
                       baseline_audit_sha256=baseline["audit_sha256"],checked_poses=checked)


def score(task):
    return dict(native_opening_success=bool(task.judge_success()),
                opening_fraction=float(task.get_door_open_percentage()))


def execute(task, observation, steps, demo, folder, *, record=True):
    folder.mkdir(parents=True, exist_ok=False)
    recorder = None
    started = time.perf_counter()
    try:
        if record:
            recorder = TrajectoryRecorder(folder/"trajectory.h5", dict(
                source=demo.row, sequence=[asdict(s) for s in steps],
                control_profile="native_recorded_absolute", model_inference=False,
                action_noise_enabled=False, task_reset_at_handoff=False,
                initialization=task.replay_initialization_audit,
                command_provenance=demo.command_provenance,
                canonical_reference_id=getattr(task,"canonical_reference_id",None)))
            recorder.observation(observation, task, score(task))
        with (folder/"events.jsonl").open("x") as events:
            def event(value):
                events.write(json.dumps(plain(value), allow_nan=False)+"\n")
                events.flush()
            def transition(action, step, reward, terminated, truncated, info, obs):
                if recorder:
                    recorder.transition(action, step.kind, reward, terminated, truncated,
                        info, obs, task, score(task), stage_id=step.id)
                else:
                    event(dict(event="reference_transition", step_id=step.id,
                        action=action, simulation_time=float(task.env.mj_datas[0].time), score=score(task)))
            result, _ = run_sequence(task, observation, steps, factories(task,demo),
                on_transition=transition, event_sink=event,
                guard=lambda operation:environment.nonmutating(task,operation), total_budget=2000)
        result.update(score(task), task_reset_count=1, handoff_physics_preserved=True,
                      model_inference=False, recorded_action_replay=True,
                      canonical_reference_id=getattr(task,"canonical_reference_id",None),
                      elapsed_seconds=time.perf_counter()-started)
        if recorder:
            result["trajectory"] = dict(transitions=recorder.count, observations=recorder.count+1,
                                         image_codec="lossless_png", stage_ids_preserved=True)
            recorder.close(result=result)
        save(folder/"result.json", result)
        return result
    except BaseException as error:
        if recorder:
            recorder.close(error=f"{type(error).__name__}: {error}")
        save(folder/"error.json", dict(error_type=type(error).__name__, error=str(error)))
        raise


def run(row, output, assets, *, seed=42, return_to_start=False,baseline_inputs=None,
        navigation_heading_mode="align_before_translation",collision_replanning=False,preserve_recorded_holds=False,
        door_physics_profile="native_datagen_seeded_door_joints_v1",endpoint_hold_steps=20,sampling_limits=None):
    if type(endpoint_hold_steps) is not int or not 0<=endpoint_hold_steps<=20:
        raise ValueError('Endpoint hold budget must be an integer from 0 to 20')
    if baseline_inputs and navigation_heading_mode!="align_before_translation":
        raise ValueError("A changed heading policy requires fresh route clearance checks")
    if baseline_inputs and collision_replanning:
        raise ValueError("Collision replanning requires fresh geometry selection")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    overall = time.perf_counter()
    save(output/"status.json", dict(state="reading_source"))
    sampler = None
    timers = {}
    try:
        demo = read(row,preserve_recorded_holds=True) if preserve_recorded_holds else read(row)
        tick = time.perf_counter()
        episode, scene_identity = export(row, assets, seed=seed)
        timers["source_export_seconds"] = time.perf_counter()-tick
        if episode["data_split"] != "train":
            raise ValueError("The ten-case pilot accepts Train sources only")
        inputs = output/"inputs"
        inputs.mkdir()
        save(inputs/"command_provenance.json",demo.command_provenance)
        save(inputs/"source_episode.json", episode)
        save(inputs/"source_robot_config.json", demo.config["robot_config"])
        save(inputs/"scene_identity.json", scene_identity)
        save(output/"status.json", dict(state="loading_reference_scene"))
        tick = time.perf_counter()
        sampler, task, observation = environment.load(episode, demo.config, output/"reference_native",door_physics_profile=door_physics_profile)
        timers["reference_scene_load_seconds"] = time.perf_counter()-tick
        save(inputs/"raw_initial_posture.json",demo.initial_qpos)
        save(inputs/"initialization_audit.json",task.replay_initialization_audit)
        projected,projection=feasible_posture(task,demo.initial_qpos)
        save(inputs/"reference_projection.json",dict(raw=demo.initial_qpos,projected=projected,changes=projection))
        demo=replace(demo,initial_qpos=projected)
        initially_aligned, initial_errors = alignment(task,demo.initial_qpos,demo.initial_qpos["base"])
        save(inputs/"initial_alignment.json", dict(passed=initially_aligned, errors=initial_errors))
        if not initially_aligned:
            raise ValueError("Native initialized state differs from feasible reference")
        save(output/"status.json",dict(state="settling_feasible_reference"))
        tick=time.perf_counter()
        settling=execute(task,observation,[Step("settle_reference","align",150,
            dict(goal=demo.initial_qpos["base"],tolerances=asdict(AlignmentLimits())))],
            demo,output/"reference_initialization",record=False)
        timers["reference_initialization_seconds"]=time.perf_counter()-tick
        if not settling["success"]:
            raise ValueError("Feasible source reference did not settle; see reference_initialization/result.json")
        canonical,reference_receipt=snapshot(task,projected)
        save(inputs/"canonical_reference.json",reference_receipt)
        reference_id=digest(inputs/"canonical_reference.json")
        task.canonical_reference_id=reference_id
        demo=replace(demo,initial_qpos=canonical)
        episode=episode_with_posture(episode,canonical)
        save(inputs/"canonical_episode.json",episode)
        observation=task.get_observations()[0]
        save(output/"status.json", dict(state="planning_navigation_start"))
        tick = time.perf_counter()
        before = physics_identity(task)
        measured_approach = base_xyyaw(task)
        approach = np.asarray(source_approach_pose(episode),dtype=float)
        save(inputs/"approach_pose_audit.json",dict(
            policy="serialized_source_pose_for_planning_and_validation_v1",
            source=approach.tolist(),measured=measured_approach.tolist(),
            position_error_m=float(np.linalg.norm(approach[:2]-measured_approach[:2])),
            heading_error_rad=float(abs(math.atan2(math.sin(approach[2]-measured_approach[2]),
                                                   math.cos(approach[2]-measured_approach[2]))))))
        if task.get_door_open_percentage() > .02:
            raise ValueError("Source target must be closed")
        free = collision_probe(task)
        if not free(approach):
            raise ValueError("Source approach fails whole-robot clearance")
        limits = SamplingLimits(**(sampling_limits or {}))
        if baseline_inputs:
            # Matched-route revalidation keeps the original route's limits.
            old_route=Path(baseline_inputs['directory'])/'mission/route.json'
            if old_route.exists():limits=SamplingLimits(**json.loads(old_route.read_text())['limits'])
            choice,audit=matched_start(task,baseline_inputs)
        else:
            navigator = AStarExecutor(task, episode["task"]["door_body_name"], approach)
            planner = navigator.planner
            block_boxes(planner,live_door_boxes(task))
            choice,audit=choose(planner,approach,free,seed=seed,limits=limits,heading_mode=navigation_heading_mode,
                                collision_replanning=collision_replanning)
        save(inputs/"candidate_audit.json", audit)
        if choice:
            case = prepare(inputs/"canonical_episode.json", inputs/"mission", choice["navigation_start"], seed=seed)
            route = route_record(inputs/"canonical_episode.json",case["target"],choice,case,limits)
            save(inputs/"mission/route.json", route)
            case["navigation_plan"] = dict(path="route.json",sha256=digest(inputs/"mission/route.json"))
            case["execution_profile"] = "absolute_recorded_commands"
            save(inputs/"mission/case.json",case)
            load_case(inputs/"mission/case.json")
        if baseline_inputs:
            old_preview=Path(baseline_inputs["directory"])/"preview.png"
            if old_preview.exists():shutil.copy2(old_preview,inputs/"preview.png")
        else:preview(planner,approach,choice,inputs/"preview.png")
        assert_same_physics(before,physics_identity(task))
        timers["navigation_preparation_seconds"] = time.perf_counter()-tick
        # The route and case are frozen before either opening attempt. Reference
        # failure never selects a replacement or silently removes this case.
        replay_budget = len(demo.commands)+endpoint_hold_steps+1
        replay_parameters=dict(endpoint_hold_steps=endpoint_hold_steps)
        if not choice:
            result = dict(state="no_valid_navigation_start",full_chain_success=False,
                          reference_success=None,reference_validation="not_run_geometry_excluded",
                          opening_commands_executed=0,preparation=audit)
        else:
            save(output/"status.json",dict(state="replaying_original_start_reference"))
            reference = execute(task,observation,[Step("source_open","replay_opening",replay_budget,replay_parameters)],
                                demo,output/"reference",record=False)
            sampler.close();sampler=None
            frozen_case, path = load_case(inputs/"mission/case.json")
            mission_episode = json.loads(path.read_text())
            save(output/"status.json",dict(state="loading_navigation_scene"))
            tick=time.perf_counter()
            sampler,task,observation=environment.load(mission_episode,demo.config,output/"mission_native",door_physics_profile=door_physics_profile)
            task.canonical_reference_id=reference_id
            save(inputs/"mission_initialization_audit.json",task.replay_initialization_audit)
            reference_mechanics=json.loads((inputs/"initialization_audit.json").read_text()).get('door_mechanics')
            mission_mechanics=task.replay_initialization_audit.get('door_mechanics')
            if reference_mechanics and reference_mechanics!=mission_mechanics:
                raise ValueError('Target-door mechanics differ between reference and navigation mission')
            timers["mission_scene_load_seconds"]=time.perf_counter()-tick
            navigation_parameters=dict(goal=frozen_case["approach_pose"],waypoints=route["waypoints"])
            if "pose_waypoints" in route:navigation_parameters["pose_waypoints"]=route["pose_waypoints"]
            stages=[Step("approach_door","navigate",500,navigation_parameters),
                    Step("align_to_demo","align",150,dict(goal=frozen_case["approach_pose"],tolerances=asdict(AlignmentLimits()))),
                    Step("open_door","replay_opening",replay_budget,replay_parameters)]
            if return_to_start:
                # Live replanning and current-posture clearance are required;
                # this does not assume the reverse closed-door route stays valid.
                stages.append(Step("return_to_origin","navigate",500,dict(goal=frozen_case["navigation_start"])))
            save(inputs/"sequence.json",[asdict(s) for s in stages])
            save(output/"status.json",dict(state="executing_continuous_mission"))
            mission=execute(task,observation,stages,demo,output/"mission")
            result=dict(state="complete",full_chain_success=mission["success"],
                reference_success=reference["success"],mission=mission,
                path_length_m=choice["path_length_m"],return_to_start=return_to_start)
        result.update(timings=timers,worker_wall_seconds=time.perf_counter()-overall,
            generation_seconds=(timers.get("source_export_seconds",0.)+timers["reference_scene_load_seconds"]+timers["reference_initialization_seconds"]+timers["navigation_preparation_seconds"]
                +timers.get("mission_scene_load_seconds",0.)+result.get("mission",{}).get("elapsed_seconds",0.)),
            generation_timing_excludes_reference_validation=True,source=row,
            source_success_frame=demo.first_success_frame,action_noise_enabled=False,
            canonical_reference_id=reference_id,reference_policy="project_coupled_fingers_then_physical_settling_v1",
            source_recorded_commands_unchanged=not preserve_recorded_holds and endpoint_hold_steps==0,
            source_prefix_commands_unchanged=not preserve_recorded_holds,
            explicit_source_command_values_unchanged=True,source_command_frames_unchanged=True,
            door_physics_profile=door_physics_profile,endpoint_hold_budget=endpoint_hold_steps,
            historical_door_joint_parameters_recovered=False,
            replay_target_profile=demo.command_provenance['profile'],
            recorded_holds_restored=preserve_recorded_holds,
            matched_navigation=baseline_inputs is not None,
            navigation_heading_mode=navigation_heading_mode,
            collision_replanning=collision_replanning,
            original_source_action_noise_enabled=demo.config["robot_config"]["action_noise_config"]["enabled"],
            exact_historical_noise_replay_claim=False,success_filter_applied=False,
            source_command_period_ms=100.,native_control_period_ms=20.,simulation_step_ms=4.)
        save(output/"result.json",result)
        save(output/"status.json",dict(state=result["state"],full_chain_success=result["full_chain_success"]))
        return result
    except BaseException as error:
        save(output/"status.json",dict(state="execution_error",error_type=type(error).__name__,error=str(error),
            elapsed_seconds=time.perf_counter()-overall,timings=timers))
        raise
    finally:
        if sampler is not None:
            sampler.close()
