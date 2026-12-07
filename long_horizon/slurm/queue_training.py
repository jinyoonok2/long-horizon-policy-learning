"""Freeze source and submit supervisor training on a prepared index."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

WORKER = '''#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$LH_RUN/source${LH_EXTRA_PATH:+:$LH_EXTRA_PATH}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1
module load cuda/12.8.1 gcc/12.4.0
cd "$LH_RUN/source"
exec "$PART_POLICY_STORE/envs/planner-vlm-20261121/bin/python" -u -m long_horizon.supervisor.train --run "$LH_RUN"
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--minimum-recover", type=int, default=200)
    p.add_argument("--time", default="24:00:00")
    p.add_argument("--model-preparation", type=Path, help="staged base model receipt (default: Qwen3.5-9B)")
    p.add_argument("--constraint", default="h100_94gb|a100_80gb")
    p.add_argument("--mem", default="64G")
    p.add_argument("--extra-path", type=Path, help="extra Python packages, e.g. accelerated kernels")
    p.add_argument("--dependency")
    p.add_argument("--task", default="nav_open_door")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--targets", choices=("attention", "all_linear"), default="attention")
    p.add_argument("--checkpoint-updates", type=int, default=200)
    p.add_argument("--no-submit", action="store_true", help="prepare the run folder only (e.g. to run on a rented GPU)")
    a = p.parse_args()
    store, root = Path(os.environ["PART_POLICY_STORE"]), Path(__file__).resolve().parents[2]
    manifest = json.loads((a.dataset / "manifest.json").read_text())
    recover = sum(c.get("recover", 0) for c in manifest["counts"]["train"].values())
    if recover < a.minimum_recover:
        raise SystemExit(f"Held: only {recover} recover examples, {a.minimum_recover} required")
    preparation = a.model_preparation or store / "maintenance/planner_initial_20261121_01/model_preparation.json"
    if json.loads(Path(preparation).read_text())["state"] != "ready":
        raise SystemExit("Base model is not staged")
    a.run.mkdir(parents=True)
    (a.run / "logs").mkdir()
    shutil.copytree(root / "long_horizon", a.run / "source/long_horizon",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
    sources = {str(f.relative_to(a.run / "source")): hashlib.sha256(f.read_bytes()).hexdigest()
               for f in sorted((a.run / "source").rglob("*.py"))}
    plan = dict(task=a.task, dataset=str(a.dataset.resolve()), model_preparation=str(Path(preparation).resolve()),
                extra_path=str(a.extra_path.resolve()) if a.extra_path else None,
                recipe=dict(epochs=a.epochs, accumulation=8, learning_rate=1e-4, rank=16, alpha=32, dropout=.05,
                            warmup_updates=20, checkpoint_updates=a.checkpoint_updates, seed=20261124, targets=a.targets),
                source_sha256=sources)
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (a.run / "worker.sh").write_text(WORKER)
    run = str(a.run.resolve())
    if a.no_submit:
        print("prepared", run)
        return
    job = subprocess.check_output(["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
        "--constraint=" + a.constraint, "--cpus-per-task=8", "--mem=" + a.mem, "--time=" + a.time, "--no-requeue",
        *(["--dependency=" + a.dependency] if a.dependency else []),
        "--export=ALL,LH_RUN=" + run + (",LH_EXTRA_PATH=" + str(a.extra_path.resolve()) if a.extra_path else ""), "--job-name=lh-train", f"--output={run}/logs/%j.out", f"--error={run}/logs/%j.err",
        run + "/worker.sh"], text=True).strip().split(";")[0]
    (a.run / "jobs.json").write_text(json.dumps(dict(training=job)) + "\n")
    print("submitted", job)


if __name__ == "__main__":
    main()
