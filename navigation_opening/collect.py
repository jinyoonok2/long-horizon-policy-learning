"""Freeze collection source, execute selected cases, and report every attempt."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import os
import time

from .missions import digest, load, save


def prepare(dataset, checkpoint, output):
    dataset, checkpoint, output = Path(dataset).resolve(), Path(checkpoint).resolve(), Path(output).resolve()
    data = json.loads((dataset/"manifest.json").read_text())
    receipt = json.loads((dataset/"receipt.json").read_text())
    if digest(dataset/"manifest.json") != receipt["manifest_sha256"]:
        raise ValueError("Dataset manifest changed")
    if not (checkpoint/"model.pt").is_file():
        raise ValueError("Missing original pretrained checkpoint")
    cases = []
    for case in data["cases"]:
        path = dataset/case["case_path"]
        if digest(path) != case["case_sha256"]:
            raise ValueError("Selected case changed")
        mission, _ = load(path)
        if mission["purpose"] != case["purpose"]:
            raise ValueError("Collection role differs from frozen mission")
        cases.append(dict(index=len(cases), case_id=case["case_id"], purpose=case["purpose"],
                          path=str(path), sha256=case["case_sha256"],
                          **{k:case[k] for k in ("data_partition", "house_index", "source_identity", "instruction") if k in case}))
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    source = output/"source"
    source.mkdir()
    shutil.copytree(root/"navigation_opening", source/"navigation_opening",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("MolmoBot", "molmospaces"):
        (source/name).symlink_to(root/name, target_is_directory=True)
    frozen = {str(p.relative_to(source)): digest(p) for p in (source/"navigation_opening").rglob("*") if p.is_file()}
    value = dict(schema_version=1, dataset=str(dataset), dataset_manifest_sha256=digest(dataset/"manifest.json"),
                 checkpoint=str(checkpoint), checkpoint_repository="allenai/MolmoBot-RBY1Multitask",
                 source_sha256=frozen, cases=cases, selected_cases=len(cases),
                 success_filter_applied=False, source_selection_replaced=False,
                 monitor_profile="framework_state", observation_only=False,
                 expert_actions_replayed=False, task_reset_at_handoff=False,
                 trajectory_format="HDF5; lossless PNG cameras; N actions and N+1 observations")
    save(output/"collection.json", value)
    (output/"logs").mkdir()
    report(output)
    return value


def worker(run, index):
    run = Path(run).resolve()
    collection = json.loads((run/"collection.json").read_text())
    for relative, sha in collection["source_sha256"].items():
        if digest(run/"source"/relative) != sha:
            raise ValueError(f"Frozen collection source changed: {relative}")
    case = collection["cases"][index]
    if digest(case["path"]) != case["sha256"]:
        raise ValueError("Frozen collection case changed")
    from .runner import run as execute
    output = run/"episodes"/case["case_id"]
    attempts = run/"attempts"
    attempts.mkdir(exist_ok=True)
    save(attempts/(case["case_id"]+".json"), dict(started_unix=time.time(),
         slurm_job_id=os.environ.get("SLURM_JOB_ID"), index=index, case_sha256=case["sha256"]))
    try:
        execute(case["path"], output, checkpoint=collection["checkpoint"])
    except BaseException as error:
        if not (output/"status.json").exists():
            output.mkdir(parents=True, exist_ok=True)
            save(output/"status.json", dict(state="execution_error", error_type=type(error).__name__, error=str(error)))
        raise


def report(run):
    run = Path(run).resolve()
    collection = json.loads((run/"collection.json").read_text())
    rows = []
    for case in collection["cases"]:
        folder = run/"episodes"/case["case_id"]
        started = (run/"attempts"/(case["case_id"]+".json")).exists()
        status = json.loads((folder/"status.json").read_text()) if (folder/"status.json").exists() else dict(state="initializing" if started else "pending")
        result = json.loads((folder/"result.json").read_text()) if (folder/"result.json").exists() else {}
        progress = json.loads((folder/"progress.json").read_text()) if (folder/"progress.json").exists() else {}
        rows.append(dict(case, state=status["state"], error=status.get("error"),
                         full_chain_success=result.get("full_chain_success", False),
                         navigation_actions=result.get("navigation_actions", 0),
                         opening_actions=result.get("opening_actions", 0),
                         recorded_transitions=result.get("trajectory", {}).get("transitions", progress.get("transitions", 0)),
                         trajectory_exists=(folder/"trajectory.h5").is_file()))
    value = dict(selected_cases=len(rows), states=dict(Counter(r["state"] for r in rows)),
                 full_chain_successes=sum(r["full_chain_success"] for r in rows),
                 recorded_transitions=sum(r["recorded_transitions"] for r in rows),
                 cases=rows, success_filter_applied=False)
    save(run/"summary.json", value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    for name in ("worker", "report"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        if name == "worker":
            command.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.dataset, args.checkpoint, args.output)
        print(json.dumps(dict(run=str(args.output), selected_cases=result["selected_cases"])))
    elif args.command == "worker":
        try:
            worker(args.run, args.index)
        finally:
            report(args.run)
    else:
        print(json.dumps(report(args.run), indent=2))


if __name__ == "__main__":
    main()
