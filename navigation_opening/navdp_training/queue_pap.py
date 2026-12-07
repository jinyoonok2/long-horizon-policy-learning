"""Freeze source and submit PAP NavDP feature rendering (array) followed by fine-tuning."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from .data import sha256

HEADER = r'''#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="$NAVDP_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces:$NAVDP_EXTRA_PATH" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1
cd "$NAVDP_RUN/source"
"$PART_PYTHON" - <<'CHECK'
import hashlib, json, os
from pathlib import Path
root = Path(os.environ["NAVDP_RUN"]); plan = json.loads((root / "plan.json").read_text())
assert hashlib.sha256(Path(plan["manifest"]).read_bytes()).hexdigest() == plan["manifest_sha256"], "Manifest changed"
CHECK
'''
RENDER = HEADER + r'''exec "$PART_PYTHON" -u -m navigation_opening.navdp_training.pap render --manifest "$NAVDP_MANIFEST" \
  --model-root "$NAVDP_MODEL" --output "$NAVDP_RUN/features" --task "$SLURM_ARRAY_TASK_ID" --tasks "$NAVDP_TASKS"
'''
TRAIN = HEADER + r'''exec "$PART_PYTHON" -u -m navigation_opening.navdp_training.pap train --manifest "$NAVDP_MANIFEST" \
  --features "$NAVDP_RUN/features" --model-root "$NAVDP_MODEL" --output "$NAVDP_RUN/training" --allowed-missing "$NAVDP_ALLOWED_MISSING"
'''
SMALL = "a16|a4000|a4500|rtx_4000_ada|rtx_5080|a40|a100_40gb|a100_80gb|h100_94gb"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--extra-path", type=Path, required=True, help="diffusers for the simulator environment")
    p.add_argument("--tasks", type=int, default=24)
    p.add_argument("--allowed-missing", type=int, default=10, help="legs whose scene failed to load")
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    a.run.mkdir(parents=True)
    (a.run / "logs").mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "tests")
    for package in ("long_horizon", "navigation_opening"):
        shutil.copytree(root / package, a.run / "source" / package, ignore=ignore)
    for name in ("MolmoBot", "molmospaces"):
        (a.run / "source" / name).symlink_to((root / name).resolve(), target_is_directory=True)
    (a.run / "render.sh").write_text(RENDER)
    (a.run / "train.sh").write_text(TRAIN)
    manifest = json.loads(a.manifest.read_text())
    plan = dict(task="NavDP point-goal fine-tuning on PAP assisted-A* navigation legs",
                manifest=str(a.manifest.resolve()), manifest_sha256=sha256(a.manifest),
                distribution=manifest["distribution"], gates=manifest["gates"], render_tasks=a.tasks,
                allowed_missing_legs=a.allowed_missing, model_root=str(a.model_root.resolve()),
                selection="calibration houses, lowest diffusion loss over 2 epochs",
                evaluation="31 development starts, navigation-only rollouts, after training")
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    env = (f"ALL,NAVDP_RUN={a.run.resolve()},NAVDP_MANIFEST={a.manifest.resolve()},NAVDP_MODEL={a.model_root.resolve()},"
           f"NAVDP_EXTRA_PATH={a.extra_path.resolve()},NAVDP_TASKS={a.tasks},NAVDP_ALLOWED_MISSING={a.allowed_missing}")
    common = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1", "--no-requeue",
              "--export=" + env, "--output=" + str(a.run.resolve() / "logs/%x_%A_%a.out"),
              "--error=" + str(a.run.resolve() / "logs/%x_%A_%a.err")]
    render = common + ["--constraint=" + SMALL, "--cpus-per-task=6", "--mem=48G", "--time=08:00:00",
                       f"--array=0-{a.tasks - 1}", "--job-name=navdp-pap-render", str(a.run.resolve() / "render.sh")]
    if a.submit:
        job = subprocess.check_output(render, text=True).strip().split(";")[0]
        train = common + ["--constraint=" + SMALL, "--cpus-per-task=8", "--mem=64G", "--time=10:00:00",
                          f"--dependency=afterany:{job}", "--job-name=navdp-pap-train", str(a.run.resolve() / "train.sh")]
        trainer = subprocess.check_output(train, text=True).strip().split(";")[0]
        (a.run / "jobs.json").write_text(json.dumps(dict(render=job, train=trainer)) + "\n")
        print("submitted", job, trainer)


if __name__ == "__main__":
    main()
