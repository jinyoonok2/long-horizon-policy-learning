"""Smoke-test the existing MolmoSpaces single-skill generators and LRL's nav -> door generator.

Each task runs one generator unchanged on a few procthor-10k train houses and writes a
summary (episodes, successes, seconds) next to its output. Plan and submit with
``python -m chain_data.smoke plan --submit``; one Slurm array task per generator.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
GENERATORS = {
    "door": "molmo_spaces.data_generation.config.door_opening_configs:DoorOpeningDataGenConfig",
    "pick": "molmo_spaces.data_generation.config.object_manipulation_datagen_configs:RBY1PickDataGenConfig",
    "nav": "molmo_spaces.data_generation.config.nav_to_obj_configs:NavToObjDataGenConfig",
}
TASKS = [
    dict(name="door", houses=[22, 25, 26], samples_per_house=2),
    dict(name="pick", houses=[1, 3, 4], samples_per_house=2),
    dict(name="nav", houses=[1, 3, 4], samples_per_house=2),
    dict(name="lrl_nav_door", houses=[22], samples_per_house=1),
]
WORKER = r'''#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$BASELINE_REPO/env.sh"
export PYTHONPATH="$BASELINE_REPO:$BASELINE_REPO/LRL_project:$PYTHONPATH" PYTHONUNBUFFERED=1
export RBY1_CUROBO_SERVER_URLS=local MUJOCO_EGL_DEVICE_ID=0
module load cuda/12.8.1 gcc/12.4.0
cd "$BASELINE_REPO"
exec "$PART_PYTHON" -u -m chain_data.smoke run --plan "$SMOKE_RUN/plan.json" --index "$SLURM_ARRAY_TASK_ID"
'''


def git_state():
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    subs = subprocess.check_output(["git", "-C", str(ROOT), "submodule", "status"], text=True)
    dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    return dict(head=head, submodules=subs.strip().splitlines(), dirty=dirty.strip().splitlines())


def run_molmospaces(task, output):
    module, name = GENERATORS[task["name"]].split(":")
    importlib.import_module(module)
    from molmo_spaces.data_generation.config_registry import get_config_class
    from molmo_spaces.data_generation.pipeline import ParallelRolloutRunner

    config = get_config_class(name)()
    config.task_sampler_config.house_inds = list(task["houses"])
    config.task_sampler_config.samples_per_house = task["samples_per_house"]
    config.num_workers = 1
    config.seed = 0
    config.data_split = "train"
    config.output_dir = output
    config.save_config()
    success, total = ParallelRolloutRunner(config).run()
    return dict(success=success, total=total)


def run_lrl(task, output):
    from lrl_molmospaces_extensions.baseline.config import BaselineConfig
    from lrl_molmospaces_extensions.baseline.runner import BaselinePipeline

    links = output / "results_links"
    links.mkdir(parents=True, exist_ok=True)
    # Simulator handle points are privileged: no point prompts or drawn markers.
    config = BaselineConfig(name="lrl_nav_door", output_root=str(output), results_root=str(links),
                            house_inds=list(task["houses"]), successes_per_door=1, max_attempts_per_door=2,
                            seed=42, point_prompt=False, draw_point=False)
    (output / "baseline_config.yaml").write_text(yaml.safe_dump(config.to_dict()))
    BaselinePipeline(config, "smoke_001").run()
    return dict(note="see run status manifest under lrl_nav_door/smoke_001")


def run(args):
    plan = json.loads(args.plan.read_text())
    task = plan["tasks"][args.index]
    output = Path(plan["output"]) / task.get("output_name", task["name"])  # several tasks may share a generator
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summary = dict(task=task, host=os.uname().nodename, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        summary.update(run_lrl(task, output) if task["name"] == "lrl_nav_door" else run_molmospaces(task, output))
        summary["status"] = "finished"
    except Exception as error:
        summary.update(status="failed", error=repr(error))
        raise
    finally:
        summary["seconds"] = round(time.time() - started, 1)
        (output / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def plan(args):
    store = Path(os.environ["PART_BASELINE_ROOT"])
    run_dir = store / "recordings" / f"smoke_{args.date}"
    output = store / "datasets" / f"smoke_{args.date}"
    if run_dir.exists():
        raise FileExistsError(run_dir)
    plan = dict(purpose="smoke test of existing generators: runtime, success, output format",
                output=str(output), split="procthor-10k train", tasks=TASKS, git=git_state())
    if args.submit:
        (run_dir / "logs").mkdir(parents=True)
        (run_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        (run_dir / "worker.sh").write_text(WORKER)
        (run_dir / "worker.sh").chmod(0o755)
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
               "--constraint=" + args.constraint, "--cpus-per-task=8", "--mem=64G", "--time=" + args.time,
               "--no-requeue", f"--array=0-{len(TASKS) - 1}", "--job-name=baseline-smoke",
               f"--export=ALL,SMOKE_RUN={run_dir},BASELINE_REPO={ROOT}",
               f"--output={run_dir}/logs/%A_%a.out", f"--error={run_dir}/logs/%A_%a.err", str(run_dir / "worker.sh")]
    if args.submit:
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        (run_dir / "jobs.json").write_text(json.dumps(dict(array=job, tasks=[t["name"] for t in TASKS])) + "\n")
        print("submitted", job, run_dir)
    else:
        print(" ".join(command))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--date", default=time.strftime("%Y%m%d"))
    p.add_argument("--constraint", default="a40|a100_40gb|a100_80gb|h100_94gb|rtx_4000_ada|a4000|a16|rtx_6000")
    p.add_argument("--time", default="04:00:00")
    p.add_argument("--submit", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    (plan if args.command == "plan" else run)(args)


if __name__ == "__main__":
    main()
