"""Freeze balanced Train generation campaigns or pilot comparisons; report every attempt."""

import argparse
import fcntl
from collections import Counter
from dataclasses import asdict
import json
import os
import random
from pathlib import Path
import shutil
import subprocess
import time

from ..missions import digest, save
from ..collision_replanning import ReplanLimits
from ..start_sampling import SamplingLimits,START_SELECTION_POLICY


def select(rows, *, per_instruction=5, selection_seed=None):
    """Choose source-valid Train recordings on distinct houses before execution.

    Unseeded selection preserves historical pilot order. Seeded campaigns sample
    houses first, then one source per house, so extra recordings do not give a
    house extra weight. Push/Pull attempts alternate in the resulting schedule.
    """
    if type(per_instruction) is not int or per_instruction < 1:
        raise ValueError("Positive integer source count per instruction required")
    if selection_seed is not None and type(selection_seed) is not int:
        raise ValueError("Selection seed must be an integer")
    eligible = [row for row in rows if row["source_split"] == "train"
                and row.get("valid_trajectory_mask") is True
                and row.get("recorded_success") is True]
    rng = random.Random(selection_seed)
    groups, houses = [], set()
    for instruction in ("Push the door open", "Pull the door open"):
        candidates = [row for row in eligible if row["task_description"] == instruction
                      and row["house"] not in houses]
        if selection_seed is not None:
            by_house = {}
            for row in candidates:
                by_house.setdefault(row["house"], []).append(row)
            order = sorted(by_house)
            rng.shuffle(order)
            candidates = [rng.choice(sorted(by_house[house], key=lambda row:
                          (row.get("part", 0), row.get("h5", ""), row.get("trajectory", ""))))
                          for house in order]
        chosen = []
        for row in candidates:
            if row["house"] in houses:
                continue
            chosen.append(row)
            houses.add(row["house"])
            if len(chosen) == per_instruction:
                break
        if len(chosen) != per_instruction:
            raise ValueError("Insufficient distinct-house Train sources for balanced selection")
        groups.append(chosen)
    return ([row for pair in zip(*groups) for row in pair] if selection_seed is not None
            else groups[0] + groups[1])


def excluded_cases(previous,baseline_run):
    """Freeze every earlier geometry exclusion; never select on opening success."""
    selected=[]
    for original in previous["cases"]:
        folder=Path(baseline_run)/"episodes"/original["case_id"]
        status=json.loads((folder/"status.json").read_text())
        if status["state"]!="no_valid_navigation_start":
            continue
        audit=folder/"inputs/candidate_audit.json"
        if json.loads(audit.read_text())["state"]!="no_valid_start":
            raise ValueError("Geometry exclusion lacks a matching preparation audit")
        case=dict(original)
        case.pop("baseline_inputs",None)
        case.update(index=len(selected),previous_index=original["index"],
                    previous_audit_sha256=digest(audit))
        selected.append(case)
    if not selected:raise ValueError("No previous geometry exclusions to retest")
    return selected


def freeze(artifacts, output, *,baseline_run=None,resample_exclusions=False,
           navigation_heading_mode="align_before_translation",collision_replanning=False,
           resample_all=False,preserve_recorded_holds=False,
           door_physics_profile="native_datagen_seeded_door_joints_v1",endpoint_hold_steps=20,
           minimum_path_m=2.,maximum_path_m=8.,per_instruction=5,selection_seed=None):
    sampling_limits=SamplingLimits(minimum_path_m=minimum_path_m,maximum_path_m=maximum_path_m)
    if baseline_run and (per_instruction != 5 or selection_seed is not None):
        raise ValueError("A matched pilot cannot override its frozen source selection")
    if resample_all and (not baseline_run or resample_exclusions):
        raise ValueError("Fresh matched-source sampling requires a baseline and cannot select exclusions only")
    if door_physics_profile not in ("native_json_scene_defaults","native_datagen_seeded_door_joints_v1"):
        raise ValueError('Unknown recorded-replay door physics profile')
    if type(endpoint_hold_steps) is not int or not 0<=endpoint_hold_steps<=20:
        raise ValueError('Endpoint hold budget must be an integer from 0 to 20')
    artifacts, output = Path(artifacts).resolve(), Path(output).resolve()
    inventory = artifacts/"sources/demonstrations/molmobot/inventory/train_trajectories.jsonl"
    rows = [dict(json.loads(line), dataset_root=str(inventory.resolve().parent))
            for line in inventory.read_text().splitlines()]
    cases = [dict(case_id=f"train_{i:03d}", index=i, seed=42, source=row)
             for i,row in enumerate(select(rows,per_instruction=per_instruction,selection_seed=selection_seed))]
    baseline_sha=None
    if resample_exclusions and not baseline_run:
        raise ValueError("Exclusion retest requires its completed baseline run")
    if navigation_heading_mode not in ("align_before_translation","path_then_final_alignment"):
        raise ValueError("Unknown navigation heading mode")
    if baseline_run and navigation_heading_mode!="align_before_translation" and not (resample_exclusions or resample_all):
        raise ValueError("The heading comparison requires fresh exclusion-case geometry checks")
    if collision_replanning and not resample_exclusions:
        raise ValueError("Collision replanning must run as a separate geometry-exclusion experiment")
    if baseline_run:
        baseline_run=Path(baseline_run).resolve()
        previous=json.loads((baseline_run/"plan.json").read_text())
        if (previous["source_split"]!="train" or
                (len(previous["cases"])!=10 and not (resample_exclusions and previous.get("resample_exclusions")))):
            raise ValueError("Expected a Train pilot or its geometry-exclusion retest")
        cases=excluded_cases(previous,baseline_run) if resample_exclusions else [dict(case) for case in previous["cases"]]
        if resample_all:
            for case in cases:case.pop('baseline_inputs',None)
        for case in ([] if resample_exclusions or resample_all else cases):
            folder=baseline_run/"episodes"/case["case_id"]/"inputs"
            audit=folder/"candidate_audit.json"
            case_path=folder/"mission/case.json"
            route=folder/"mission/route.json"
            if not audit.exists():raise ValueError("Baseline case lacks frozen geometry provenance")
            case["baseline_inputs"]=dict(directory=str(folder),audit_sha256=digest(audit),
                case_sha256=digest(case_path) if case_path.exists() else None,
                route_sha256=digest(route) if route.exists() else None)
        baseline_sha=digest(baseline_run/"plan.json")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    shutil.copytree(root/"navigation_opening", output/"source/navigation_opening",
                   ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    upstream = {}
    for name in ("MolmoBot", "molmospaces"):
        (output/"source"/name).symlink_to((root/name).resolve(), target_is_directory=True)
        upstream[name] = subprocess.check_output(["git","-C",str(root/name),"rev-parse","HEAD"],text=True).strip()
    plan = dict(schema_version=1, cases=cases, source_split="train", assets=str(artifacts/"sources/simulator"),
        inventory_sha256=digest(inventory), upstream=upstream,
        source_sha256={str(p.relative_to(output/"source")):digest(p) for p in (output/"source/navigation_opening").rglob("*") if p.is_file()},
        selection=("all prior sources and seeds; fresh geometry sampling without replacement" if resample_all else "all prior geometry exclusions, with original sources/seeds and explicit sampling limits" if resample_exclusions else f"{per_instruction} source-valid Push and {per_instruction} source-valid Pull, one source per house; " + ("seeded house sampling, alternating instructions" if selection_seed is not None else "original inventory order")),
        per_instruction=per_instruction,selection_seed=selection_seed,
        run_kind="train_generation_campaign" if per_instruction != 5 or selection_seed is not None else "train_pilot",
        source_repository="allenai/molmobot-data", source_revision="159a5aecaf2ba73855940ad325b477b27d85da73",
        baseline_run=str(baseline_run) if baseline_run else None,baseline_plan_sha256=baseline_sha,
        comparison=("same ten sources/seeds; fresh starts with current clearance and explicit replay-target policy; combined regression, not a single-factor ablation" if resample_all else "fresh geometry checks under explicit sampling limits and start-selection policy; original source identities and seeds" if resample_exclusions else "same sources/seeds and prior accepted starts/routes; prior geometry exclusions preserved" if baseline_run else "new frozen starts"),
        resample_exclusions=resample_exclusions,
        resample_all=resample_all,
        sampling_limits=asdict(sampling_limits),
        start_selection_policy=("matched_frozen_routes" if baseline_run and not (resample_all or resample_exclusions)
                                else START_SELECTION_POLICY),
        preserve_recorded_holds=preserve_recorded_holds,
        door_physics_profile=door_physics_profile,endpoint_hold_steps=endpoint_hold_steps,
        historical_door_joint_parameters_recovered=False,
        navigation_heading_mode=navigation_heading_mode,
        collision_replanning=collision_replanning,
        collision_replanning_limits=asdict(ReplanLimits()) if collision_replanning else None,
        changed_factor=("collision-informed replanning; travel heading/source/seed/candidate budget/distance/clearance/opening unchanged" if collision_replanning else "travel headings and final rotation; source/seed/budget/distance/clearance/opening unchanged" if navigation_heading_mode!="align_before_translation" else None),
        reference_policy="project_coupled_fingers_then_physical_settling_v1",
        yaw_policy="periodic_site_yaw_per_simulation_step_v1",
        map_clearance_policy=("matched_route_full_robot_revalidation_no_new_sampling"
                              if baseline_run and not (resample_exclusions or resample_all) else "live_door_robot_radius_v1"),
        geometry_exclusions_skip_opening_reference=True,
        opening_executor=("explicit_source_commands_with_recorded_holds_v1" if preserve_recorded_holds else "recorded_absolute_actions_with_bounded_endpoint_hold_v1" if endpoint_hold_steps else "recorded_absolute_actions_without_resampling"),model_inference=False,
        metric="native ordinary door-opening success during replay; not retained-grasp certification",
        navigation_environment_contacts_allowed=False,handoff_door_fraction_tolerance=.02,
        opening_contacts_expected=True,
        success_filter_applied=False,replacement_on_failure=False,return_to_start=False,
        sequence=["navigate","align","replay_opening"],
        extension="registered step factories; repeated navigation or additional skills can follow opening",
        reference="paired source-start opening replay for geometry-eligible cases; skipped for geometry exclusions",
        geometry=f"{minimum_path_m:g}–{maximum_path_m:g} m A* route; >={sampling_limits.minimum_straight_line_m:g} m straight-line; live door barriers and sampled whole-robot clearance",
        timing="cold worker total, generation excluding only reference replay, per-stage wall/physics-render/recording breakdown")
    save(output/"plan.json",plan)
    save(output/"receipt.json",dict(plan_sha256=digest(output/"plan.json")))
    (output/"logs").mkdir()
    report(output)
    return dict(run=str(output),cases=len(cases))


def load(run):
    run=Path(run).resolve()
    plan=json.loads((run/"plan.json").read_text())
    if digest(run/"plan.json") != json.loads((run/"receipt.json").read_text())["plan_sha256"]:
        raise ValueError("Pilot selection changed")
    for name,sha in plan["source_sha256"].items():
        if digest(run/"source"/name)!=sha:
            raise ValueError("Frozen pilot implementation changed")
    for name,revision in plan["upstream"].items():
        if subprocess.check_output(["git","-C",str(run/"source"/name),"rev-parse","HEAD"],text=True).strip()!=revision:
            raise ValueError("Pinned native implementation changed")
    return run,plan


def worker(run,index):
    began=time.perf_counter()
    run,plan=load(run)
    case=plan["cases"][index]
    folder=run/"episodes"/case["case_id"]
    attempts=run/"attempts";attempts.mkdir(exist_ok=True)
    marker=attempts/(case["case_id"]+".json")
    if marker.exists() or folder.exists():
        raise FileExistsError("Preserve earlier attempt; use a fresh version for corrections")
    save(marker,dict(index=index,slurm_job_id=os.environ.get("SLURM_JOB_ID"),started_unix=time.time()))
    try:
        tick=time.perf_counter()
        from ..native import select_allocated_egl_device
        device=select_allocated_egl_device()
        device_seconds=time.perf_counter()-tick
        from .runtime import run as execute
        value=execute(case["source"],folder,plan["assets"],seed=case["seed"],return_to_start=plan["return_to_start"],
                      baseline_inputs=case.get("baseline_inputs"),navigation_heading_mode=plan.get("navigation_heading_mode","align_before_translation"),
                      collision_replanning=plan.get("collision_replanning",False),
                      preserve_recorded_holds=plan.get("preserve_recorded_holds",False),
                      door_physics_profile=plan.get('door_physics_profile','native_json_scene_defaults'),
                      endpoint_hold_steps=plan.get('endpoint_hold_steps',0),
                      sampling_limits=plan.get('sampling_limits'))
        value["device"]=device
        value["timings"]["device_initialization_seconds"]=device_seconds
        value["generation_seconds"]+=device_seconds
        value["cold_worker_wall_seconds"]=time.perf_counter()-began
        save(folder/"result.json",value)
    except BaseException as error:
        if not (folder/"status.json").exists():
            folder.mkdir(parents=True,exist_ok=True)
            save(folder/"status.json",dict(state="execution_error",error_type=type(error).__name__,error=str(error)))
        raise


def report(run):
    # Workers finish concurrently; serialize shared aggregate publication.
    with (Path(run)/"report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _report(run)


def _report(run):
    run=Path(run).resolve()
    plan=json.loads((run/"plan.json").read_text())
    rows=[]
    for case in plan["cases"]:
        folder=run/"episodes"/case["case_id"]
        status=json.loads((folder/"status.json").read_text()) if (folder/"status.json").exists() else dict(state="initializing" if (run/"attempts"/(case["case_id"]+".json")).exists() else "pending")
        result=json.loads((folder/"result.json").read_text()) if (folder/"result.json").exists() else {}
        rows.append(dict(case_id=case["case_id"],house=case["source"]["house"],instruction=case["source"]["task_description"],
            state=status["state"],error=status.get("error"),full_chain_success=result.get("full_chain_success",False),
            reference_success=result.get("reference_success"),generation_seconds=result.get("generation_seconds"),
            geometry_reason=result.get('preparation',{}).get('reason'),
            distance_band=result.get('preparation',{}).get('selected_distance_band'),
            opening_replay_skipped=result.get('reference_validation')=='not_run_geometry_excluded',
            cold_worker_wall_seconds=result.get("cold_worker_wall_seconds"),path_length_m=result.get("path_length_m"),
            stages=result.get("mission",{}).get("steps",[]),source=case["source"],
            trajectory=str(folder/"mission/trajectory.h5") if (folder/"mission/trajectory.h5").exists() else None))
    value=dict(selected_cases=len(rows),states=dict(Counter(r["state"] for r in rows)),
        full_chain_successes=sum(r["full_chain_success"] for r in rows),
        reference_successes=sum(r["reference_success"] is True for r in rows),
        reference_checks_executed=sum(r['reference_success'] is not None for r in rows),
        sampling_limits=plan.get("sampling_limits"),start_selection_policy=plan.get("start_selection_policy"),
        comparison=plan.get("comparison"),baseline_run=plan.get("baseline_run"),
        navigation_heading_mode=plan.get("navigation_heading_mode","align_before_translation"),
        collision_replanning=plan.get("collision_replanning",False),
        opening_executor=plan.get('opening_executor'),
        map_clearance_policy=plan.get('map_clearance_policy'),
        door_physics_profile=plan.get('door_physics_profile','native_json_scene_defaults'),
        endpoint_hold_budget=plan.get('endpoint_hold_steps',0),
        reference_policy=plan.get("reference_policy"),yaw_policy=plan.get("yaw_policy"),
        success_filter_applied=False,model_inference=False,cases=rows)
    save(run/"summary.json",value)
    (run/"dataset.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    # Current explanations are centralized; evidence stays JSON/JSONL.
    return {k:v for k,v in value.items() if k!="cases"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    p=commands.add_parser("freeze");p.add_argument("--artifacts",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--baseline-run",type=Path);p.add_argument("--resample-exclusions",action="store_true")
    p.add_argument("--navigation-heading-mode",choices=("align_before_translation","path_then_final_alignment"),default="align_before_translation")
    p.add_argument('--collision-replanning',action='store_true')
    p.add_argument('--resample-all',action='store_true')
    p.add_argument('--preserve-recorded-holds',action='store_true')
    p.add_argument('--door-physics-profile',choices=('native_json_scene_defaults','native_datagen_seeded_door_joints_v1'),default='native_datagen_seeded_door_joints_v1')
    p.add_argument('--endpoint-hold-steps',type=int,default=20)
    p.add_argument('--minimum-path',type=float,default=2.)
    p.add_argument('--maximum-path',type=float,default=8.)
    p.add_argument('--per-instruction',type=int,default=5)
    p.add_argument('--selection-seed',type=int)
    for name in ("worker","report"):
        p=commands.add_parser(name);p.add_argument("--run",type=Path,required=True)
        if name=="worker":p.add_argument("--index",type=int,required=True)
    args=parser.parse_args()
    if args.command=="freeze":value=freeze(args.artifacts,args.output,baseline_run=args.baseline_run,resample_exclusions=args.resample_exclusions,navigation_heading_mode=args.navigation_heading_mode,collision_replanning=args.collision_replanning,resample_all=args.resample_all,preserve_recorded_holds=args.preserve_recorded_holds,door_physics_profile=args.door_physics_profile,endpoint_hold_steps=args.endpoint_hold_steps,minimum_path_m=args.minimum_path,maximum_path_m=args.maximum_path,per_instruction=args.per_instruction,selection_seed=args.selection_seed)
    elif args.command=="worker":
        try:worker(args.run,args.index)
        finally:report(args.run)
        return
    else:value=report(args.run)
    print(json.dumps(value,indent=2))


if __name__=="__main__":main()
