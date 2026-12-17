"""CPU Slurm array that turns recorded chains into training inputs, a few houses per task.

Steps (chosen per plan, run in this order for each task's houses):

- `setup_maps`: `onboard.setup_map build` for the task's houses (train split; existing maps are kept). Each house
  is given to one task only, so two tasks never write the same map.
- `pointing`: `pointing.export` for the task's houses of one dataset -> prepared/pointing/<dataset>/examples_<part>.jsonl.
- `navdp`: `navdp.export` for the task's houses of one dataset -> prepared/navdp/<dataset>/manifest_<part>.jsonl + one h5
  per chain (chains recorded after the head-depth fix only).
- `supervisor`: `supervisor.export` for the task's houses of one dataset -> prepared/supervisor/<dataset>/rows_<part>.jsonl
  + one h5 per chain (successful, retry and door-segment chains).

A task = one dataset and up to `--houses-per-task` of its houses that have chain records. Houses are listed when
the plan is made, so a plan for datasets that are still being generated is made later: `--after JOBID` submits a
one-task CPU job that waits for JOBID (afterany) and then makes and submits this plan.

    python -m prepare.array plan --name prep_main_20261213 --datasets chain_wave2_20261208 ... [--submit]
    python -m prepare.array plan --name prep_recovery_20261213 --datasets chain_recovery_20261211 --after 7157088 --submit
    python -m prepare.array run --plan RUN_DIR/plan.json --index 0
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
STEPS = ("setup_maps", "pointing", "navdp", "supervisor")
PACKAGES = ("prepare", "onboard", "pointing", "chain_data", "navdp", "supervisor")

WORKER = r'''#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$BASELINE_REPO/env.sh"
# prepare, onboard, pointing, chain_data, navdp and supervisor come from the copy made at submission; the rest (submodules,
# navigation_opening) from the worktree.
export PYTHONPATH="$PREP_RUN/code:$BASELINE_REPO:$BASELINE_REPO/LRL_project:$BASELINE_REPO/MolmoBot/MolmoBot:$PYTHONPATH"
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
cd "$PREP_RUN/code"
exec "$PART_PYTHON" -u -m prepare.array run --plan "$PREP_RUN/plan.json" --index "$SLURM_ARRAY_TASK_ID"
'''

AFTER = r'''#!/usr/bin/env bash
set -euo pipefail
source "$BASELINE_REPO/env.sh"
export PYTHONPATH="$BASELINE_REPO:$PYTHONPATH" PYTHONUNBUFFERED=1
cd "$BASELINE_REPO"
exec "$PART_PYTHON" -u -m prepare.array plan {args} --submit
'''


def chain_houses(dataset: Path) -> list[int]:
    """Houses of a dataset with at least one saved chain record."""
    houses = {int(p.parent.name.split("_")[1]) for p in dataset.glob("house_*/chain_records/house_*/trial_*.json")}
    return sorted(houses)


def make_tasks(datasets: list[str], per_task: int) -> list[dict]:
    tasks, mapped = [], set()
    for name in datasets:
        dataset = STORE / "datasets" / name
        if not dataset.is_dir():
            print("skipped (no such dataset):", name)
            continue
        houses = chain_houses(dataset)
        for start in range(0, len(houses), per_task):
            chunk = houses[start:start + per_task]
            new = [h for h in chunk if h not in mapped]
            mapped.update(new)
            tasks.append(dict(dataset=name, houses=chunk, map_houses=new, part=f"p{start // per_task:03d}"))
    return tasks


def plan(args):
    from chain_data.pilot import git_state
    run_dir = STORE / "recordings" / args.name
    if run_dir.exists():
        raise FileExistsError(run_dir)
    sbatch = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=cpu", "--no-requeue"]
    export = f"--export=ALL,PREP_RUN={run_dir},BASELINE_REPO={ROOT}"
    if args.after:  # make the plan later, when the datasets are complete
        forward = ["--name", args.name, "--datasets", *args.datasets, "--steps", *args.steps,
                   "--houses-per-task", str(args.houses_per_task), "--mem", args.mem, "--time", args.time,
                   "--parallel", str(args.parallel), "--purpose", args.purpose]
        pending = STORE / "recordings" / f"{args.name}.pending"
        command = sbatch + ["--cpus-per-task=1", "--mem=4G", "--time=00:30:00", f"--dependency=afterany:{args.after}",
                            "--job-name=prep_plan", export, f"--output={pending}.out", str(pending) + ".sh"]
        if not args.submit:
            print(" ".join(command))
            return
        Path(str(pending) + ".sh").write_text(AFTER.format(args=shlex.join(forward)))
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        print("plan job", job, "after", args.after, "->", run_dir)
        return
    tasks = make_tasks(args.datasets, args.houses_per_task)
    record = dict(name=args.name, purpose=args.purpose, datasets=args.datasets, steps=args.steps,
                  houses_per_task=args.houses_per_task, tasks=tasks, git=git_state())
    command = sbatch + ["--cpus-per-task=2", "--mem=" + args.mem, "--time=" + args.time,
                        f"--array=0-{len(tasks) - 1}%{args.parallel}", "--job-name=prep", export,
                        f"--output={run_dir}/logs/%A_%a.out", f"--error={run_dir}/logs/%A_%a.err",
                        str(run_dir / "worker.sh")]
    print(len(tasks), "tasks,", sum(len(t["houses"]) for t in tasks), "dataset houses,",
          sum(len(t["map_houses"]) for t in tasks), "setup-map houses")
    if not args.submit:
        print(" ".join(command))
        return
    dirty = [line for line in record["git"]["dirty"] if any(f" {p}/" in line for p in PACKAGES)]
    if dirty:
        raise RuntimeError("commit before submitting: " + str(dirty))
    (run_dir / "logs").mkdir(parents=True)
    for package in PACKAGES:
        shutil.copytree(ROOT / package, run_dir / "code" / package, ignore=shutil.ignore_patterns("__pycache__"))
    (run_dir / "plan.json").write_text(json.dumps(record, indent=1) + "\n")
    (run_dir / "worker.sh").write_text(WORKER)
    (run_dir / "worker.sh").chmod(0o755)
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    (run_dir / "jobs.json").write_text(json.dumps(dict(array=job, tasks=len(tasks))) + "\n")
    print("submitted", job, run_dir)


def run(args):
    record = json.loads(Path(args.plan).read_text())
    task = record["tasks"][args.index]
    python = [sys.executable, "-u", "-m"]
    print(json.dumps({k: v for k, v in task.items() if k != "houses"}), len(task["houses"]), "houses", flush=True)
    if "setup_maps" in record["steps"] and task["map_houses"]:
        subprocess.run(python + ["onboard.setup_map", "build", "--houses", *map(str, task["map_houses"])], check=True)
    if "pointing" in record["steps"]:
        subprocess.run(python + ["pointing.export", "--dataset", task["dataset"], "--part", task["part"],
                                 "--houses", *map(str, task["houses"])], check=True)
    if "navdp" in record["steps"]:
        subprocess.run(python + ["navdp.export", "--dataset", task["dataset"], "--part", task["part"],
                                 "--houses", *map(str, task["houses"])], check=True)
    if "supervisor" in record["steps"]:
        subprocess.run(python + ["supervisor.export", "--dataset", task["dataset"], "--part", task["part"],
                                 "--houses", *map(str, task["houses"])], check=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--name", required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--steps", nargs="+", default=["setup_maps", "pointing", "navdp"], choices=STEPS)
    p.add_argument("--houses-per-task", type=int, default=40)
    p.add_argument("--purpose", default="training inputs from recorded chains")
    p.add_argument("--mem", default="8G")
    p.add_argument("--time", default="04:00:00")
    p.add_argument("--parallel", type=int, default=40)
    p.add_argument("--after", default=None, help="make and submit the plan after this job ends (afterany)")
    p.add_argument("--submit", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    plan(args) if args.cmd == "plan" else run(args)


if __name__ == "__main__":
    main()
