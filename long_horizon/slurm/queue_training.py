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
source /u/xna8aw/workspace/part-aware-policy-learning/env.sh
export PYTHONPATH="$LH_RUN/source" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1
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
    a = p.parse_args()
    store, root = Path(os.environ["PART_POLICY_STORE"]), Path(__file__).resolve().parents[2]
    manifest = json.loads((a.dataset / "manifest.json").read_text())
    recover = sum(c.get("recover", 0) for c in manifest["counts"]["train"].values())
    if recover < a.minimum_recover:
        raise SystemExit(f"Held: only {recover} recover examples, {a.minimum_recover} required")
    preparation = store / "maintenance/planner_initial_20261121_01/model_preparation.json"
    a.run.mkdir(parents=True)
    (a.run / "logs").mkdir()
    shutil.copytree(root / "long_horizon", a.run / "source/long_horizon",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
    sources = {str(f.relative_to(a.run / "source")): hashlib.sha256(f.read_bytes()).hexdigest()
               for f in sorted((a.run / "source").rglob("*.py"))}
    plan = dict(task="nav_open_door", dataset=str(a.dataset.resolve()), model_preparation=str(preparation),
                recipe=dict(epochs=1, accumulation=8, learning_rate=1e-4, rank=16, alpha=32, dropout=.05,
                            warmup_updates=20, checkpoint_updates=200, seed=20261124), source_sha256=sources)
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (a.run / "worker.sh").write_text(WORKER)
    run = str(a.run.resolve())
    job = subprocess.check_output(["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
        "--constraint=h100_94gb|a100_80gb", "--cpus-per-task=8", "--mem=64G", "--time=" + a.time, "--no-requeue",
        "--export=ALL,LH_RUN=" + run, "--job-name=lh-train", f"--output={run}/logs/%j.out", f"--error={run}/logs/%j.err",
        run + "/worker.sh"], text=True).strip().split(";")[0]
    (a.run / "jobs.json").write_text(json.dumps(dict(training=job)) + "\n")
    print("submitted", job)


if __name__ == "__main__":
    main()
