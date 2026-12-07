"""Queue a disjoint Train extension using an earlier campaign's frozen executor."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

from navigation_opening.missions import digest, save
from navigation_opening.sequences.pilot import load, select, report


PROTOCOL_FIELDS = ("source_repository", "source_revision", "sampling_limits", "start_selection_policy",
    "navigation_heading_mode", "collision_replanning", "preserve_recorded_holds", "door_physics_profile",
    "endpoint_hold_steps", "reference_policy", "yaw_policy", "map_clearance_policy", "opening_executor",
    "model_inference", "sequence", "return_to_start", "success_filter_applied", "replacement_on_failure")


def select_new(rows, prior_plans, *, per_instruction, seed):
    excluded = {c["source"]["house"] for plan in prior_plans for c in plan["cases"]}
    # Carry exclusions through successive extensions, even when only the most
    # recent extension is supplied as the next execution template.
    excluded.update(house for plan in prior_plans for house in plan.get("excluded_house_ids", []))
    eligible = [row for row in rows if row["house"] not in excluded]
    selected = select(eligible, per_instruction=per_instruction, selection_seed=seed)
    numbers = [int(match.group(1)) for plan in prior_plans for c in plan["cases"]
               if (match := re.fullmatch(r"train_(\d+)", c["case_id"]))]
    return selected, sorted(excluded), max(numbers, default=-1)+1


def freeze(previous, exclusions, output, *, per_instruction=100, seed=43):
    previous, template = load(previous)
    if (template.get("run_kind") != "train_generation_campaign" or template.get("model_inference") is not False
            or template.get("source_split") != "train"):
        raise ValueError("Use a frozen Train recorded-replay generation campaign")
    inventory = Path(template["assets"]).parent/"demonstrations/molmobot/inventory/train_trajectories.jsonl"
    if digest(inventory) != template["inventory_sha256"]:
        raise ValueError("Original Train source inventory changed")
    provenance, prior_plans = [], []
    seen = set()
    for path in (previous, *map(Path, exclusions)):
        path, plan = load(path)
        if path in seen:
            continue
        seen.add(path)
        if plan["source_split"] != "train" or any(c["source"]["source_split"] != "train" for c in plan["cases"]):
            raise ValueError("House exclusions must come from declared Train sources")
        prior_plans.append(plan)
        provenance.append(dict(run=str(path), plan_sha256=digest(path/"plan.json"),
                               houses=sorted({c["source"]["house"] for c in plan["cases"]})))
    rows = [dict(json.loads(line), dataset_root=str(inventory.resolve().parent))
            for line in inventory.read_text().splitlines()]
    selected, excluded, offset = select_new(rows, prior_plans, per_instruction=per_instruction, seed=seed)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(previous/"source", output/"source", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    plan = copy.deepcopy(template)
    plan.update(cases=[dict(case_id=f"train_{offset+i:03d}", index=i, seed=42, source=row)
                       for i,row in enumerate(selected)],
        per_instruction=per_instruction, selection_seed=seed, baseline_run=None, baseline_plan_sha256=None,
        resample_exclusions=False, resample_all=False,
        selection=f"{per_instruction} source-valid Push and {per_instruction} source-valid Pull; seeded house sampling, one source per house, alternating instructions; exclude all houses in source_exclusion_runs before selection",
        comparison="new disjoint Train source houses; identical frozen execution protocol; not a paired-method comparison",
        changed_factor="new source houses; execution code and policies unchanged",
        execution_snapshot=dict(run=str(previous),plan_sha256=digest(previous/"plan.json")),
        source_exclusion_runs=provenance, excluded_house_ids=excluded, case_id_offset=offset,
        source_exclusions_use_outcomes=False)
    if any(plan[key] != template[key] for key in PROTOCOL_FIELDS):
        raise ValueError("An extension must keep the original execution protocol")
    save(output/"plan.json", plan)
    save(output/"receipt.json", dict(plan_sha256=digest(output/"plan.json")))
    (output/"logs").mkdir()
    load(output)  # Verify the entire cloned snapshot and native revisions.
    shutil.copy2(__file__, output/"queue_campaign.py")
    report(output)
    return output, plan


def prepare(run):
    """Install only frozen-case dependencies, then validate every selected source."""
    from molmospaces_resources import split_query_tokens
    from molmo_spaces.molmo_spaces_constants import get_resource_manager
    from molmo_spaces.utils.lazy_loading_utils import find_object_paths
    from navigation_opening.sequences.source import read
    from navigation_opening.source_episodes import export
    import os

    run, plan = load(run)
    began = time.perf_counter()
    assets = Path(os.environ["MLSPACES_ASSETS_DIR"])
    cache = Path(os.environ["MLSPACES_CACHE_DIR"])
    versions = json.loads((Path(plan["assets"])/"package_versions.json").read_text())
    state = dict(state="staging_scenes",plan_sha256=digest(run/"plan.json"),
        selected_cases=len(plan["cases"]),selected_sources_unchanged=True,robot_actions_executed=False)
    save(run/"preparation.json",state)
    try:
        manager = get_resource_manager()
        if manager.versions != versions:
            raise ValueError("Native asset versions differ from the frozen source catalog")
        packages, index_hashes = {}, {}
        for family in ("procthor-objaverse", "procthor-10k", "holodeck-objaverse"):
            source = family+"-train"
            index = cache/"scenes"/source/versions["scenes"][source]/"mjthor_resource_file_to_size_mb.json"
            values = json.loads(index.read_text()); index_hashes[source] = digest(index)
            for case in plan["cases"]:
                # Stage candidate-family packages; unique scene/body matching is
                # still required. Existing packages and extracted meshes are reused.
                package = f"{source}_train_{case['source']['house']}.tar.zst"
                if package in values:
                    packages.setdefault(source, []).append(package)
        packages = {key:sorted(set(value)) for key,value in packages.items()}
        save(run/"scene_staging.json",dict(packages=packages,versions=versions["scenes"],
                                           index_sha256=index_hashes))
        manager.install_packages("scenes",packages)
        state["state"] = "checking_sources"; save(run/"preparation.json",state)
        preflight, paths = [], {}
        for case in plan["cases"]:
            try:
                demo = read(case["source"])
                episode, scene = export(case["source"],plan["assets"],seed=case["seed"])
                if episode["data_split"] != "train":
                    raise ValueError("Source is not Train")
                row = dict(case_id=case["case_id"],house=case["source"]["house"],state="ready",
                           command_count=len(demo.commands),scene=scene)
                xml = assets/"scenes"/(scene["family"]+"-train")/f"train_{row['house']}_ceiling.xml"
                if not xml.is_file() or digest(xml) != scene["sha256"]:
                    raise ValueError("Install-side scene differs from the resolved source scene")
                for source, relative in find_object_paths(xml,exclude_thor=True):
                    paths.setdefault(source,set()).add(str(relative))
            except Exception as error:
                row = dict(case_id=case["case_id"],house=case["source"]["house"],state="source_preflight_error",
                           error_type=type(error).__name__,error=str(error))
            preflight.append(row)
            with (run/"preflight_progress.jsonl").open("a") as stream:
                stream.write(json.dumps(row)+"\n")
            if len(preflight)%20 == 0:
                print(json.dumps(dict(preflight=len(preflight),total=len(plan["cases"]),
                                     errors=sum(row["state"]!="ready" for row in preflight))),flush=True)
        errors = sum(row["state"] != "ready" for row in preflight)
        save(run/"preflight.json",dict(cases=preflight,errors=errors,selection_unchanged=True,
            renderer_initialized=False,robot_actions_executed=False,mujoco_compilation_checked=False))
        if errors:
            raise ValueError(f"{errors} frozen sources failed preparation; no replacements were selected")
        objects = {source:manager.find_archives("objects",source,sorted(values)) for source,values in paths.items()}
        tokens = {token for values in paths.values() for name in values for token in split_query_tokens(Path(name).name)}
        grasps = set()
        for token in sorted(tokens):
            grasps.update(manager.index_lookup("grasps","droid_objaverse",token))
        state.update(state="staging_object_dependencies",object_packages=objects,
                     grasp_packages={"droid_objaverse":sorted(grasps)})
        save(run/"preparation.json",state)
        manager.install_packages("objects",objects)
        manager.install_packages("grasps",{"droid_objaverse":sorted(grasps)})
        state.update(state="ready",source_preflight_ready=len(preflight),elapsed_seconds=time.perf_counter()-began)
        save(run/"preparation.json",state)
        print(json.dumps(dict(state="ready",source_preflight_ready=len(preflight))),flush=True)
    except BaseException as error:
        state.update(state="error",error_type=type(error).__name__,error=str(error))
        save(run/"preparation.json",state)
        raise


def submit(run, *, concurrency=4):
    if type(concurrency) is not int or concurrency<1:
        raise ValueError("Positive integer concurrency required")
    run, plan = load(run)
    if (run/"jobs.json").exists():
        raise FileExistsError("A submission receipt already exists; do not duplicate the batch")
    tool = run/"queue_campaign.py"
    prep = run/"prepare.sh"
    prep.write_text('''#!/usr/bin/env bash
set -euo pipefail
: "${NAV_REPLAY_RUN:?Set frozen generation run}"
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$NAV_REPLAY_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONUNBUFFERED=1
exec "$PART_PYTHON" -u "$NAV_REPLAY_RUN/queue_campaign.py" prepare --run "$NAV_REPLAY_RUN"
''')
    final = run/"report.sh"
    final.write_text('''#!/usr/bin/env bash
set -euo pipefail
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$NAV_REPLAY_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces"
cd "$NAV_REPLAY_RUN/source"
"$PART_PYTHON" -u -m navigation_opening.sequences.pilot report --run "$NAV_REPLAY_RUN"
sacct -j "$NAV_REPLAY_ARRAY_JOB" --format=JobID,State,ExitCode,Elapsed,MaxRSS --parsable2 > "$NAV_REPLAY_RUN/slurm_accounting.txt"
''')
    worker = run/"source/navigation_opening/slurm/replay_pilot.sh"
    for path in (prep,final,worker):
        subprocess.run(["bash","-n",str(path)],check=True)
    def queue(args):
        return subprocess.check_output(["sbatch","--parsable",*args],text=True).strip().split(";")[0]
    export = "--export=ALL,NAV_REPLAY_RUN="+str(run)
    preparation = queue(["--account=xna8aw_base","--partition=cpu","--cpus-per-task=2","--mem=8G",
        "--time=02:00:00",export,"--job-name=pap-train200-more-assets",
        "--output="+str(run/"logs/preparation_%j.out"),"--error="+str(run/"logs/preparation_%j.err"),str(prep)])
    receipt = dict(preparation=preparation,cases=len(plan["cases"]),concurrency=concurrency,
        state="preparation_submitted",plan_sha256=digest(run/"plan.json"),
        preparation_script_sha256=digest(tool),execution_snapshot=plan["execution_snapshot"],
        disjoint_from=plan["source_exclusion_runs"],source_exclusions_use_outcomes=False)
    save(run/"jobs.json",receipt)
    args = ["--dependency=afterok:"+preparation,f"--array=0-{len(plan['cases'])-1}%{concurrency}",
        "--time=01:00:00","--constraint=rtx_4000_ada",export,"--job-name=pap-navopen-train200-more",
        "--output="+str(run/"logs/%A_%a.out"),"--error="+str(run/"logs/%A_%a.err"),str(worker)]
    array = queue(args)
    receipt.update(array=array,state="array_submitted",submission_args=args,gpu_per_worker=1,
                   cpus_per_worker=4,memory_per_worker="32G",per_attempt_scheduler_limit_minutes=60)
    save(run/"jobs.json",receipt)
    final_job = queue(["--account=xna8aw_base","--partition=cpu","--cpus-per-task=1","--mem=8G",
        "--time=00:20:00","--dependency=afterany:"+array,export+",NAV_REPLAY_ARRAY_JOB="+array,
        "--job-name=pap-train200-more-report","--output="+str(run/"logs/report_%j.out"),
        "--error="+str(run/"logs/report_%j.err"),str(final)])
    receipt.update(report=final_job,state="submitted")
    save(run/"jobs.json",receipt)
    return dict(run=str(run),**receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    p=commands.add_parser("queue")
    p.add_argument("--previous-run",type=Path,required=True)
    p.add_argument("--exclude-run",type=Path,action="append",default=[])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--per-instruction",type=int,default=100)
    p.add_argument("--selection-seed",type=int,default=43)
    p.add_argument("--concurrency",type=int,default=4)
    p=commands.add_parser("prepare");p.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.run)
    else:
        run,_=freeze(args.previous_run,args.exclude_run,args.output,
                     per_instruction=args.per_instruction,seed=args.selection_seed)
        print(json.dumps(submit(run,concurrency=args.concurrency),indent=2))


if __name__=="__main__":main()
