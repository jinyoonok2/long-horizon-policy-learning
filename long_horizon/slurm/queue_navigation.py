"""Freeze source and submit navigation-only rollouts (A*, pretrained NavDP, fine-tuned NavDP)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from .queue import cases

WORKER = r'''#!/usr/bin/env bash
set -uo pipefail
ulimit -c 0
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="$LH_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces:$LH_EXTRA_PATH" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1
cd "$LH_RUN/source"
count=$("$PART_PYTHON" -c 'import json,os;print(len(json.load(open(os.environ["LH_RUN"]+"/plan.json"))["chunks"][int(os.environ["SLURM_ARRAY_TASK_ID"])]))')
for ((e=0; e<count; e++)); do
  mapfile -t args < <("$PART_PYTHON" -c 'import json,os,sys;r=json.load(open(os.environ["LH_RUN"]+"/plan.json"));print("\n".join(r["episodes"][r["chunks"][int(os.environ["SLURM_ARRAY_TASK_ID"])][int(sys.argv[1])]]["args"]))' "$e")
  out="${args[3]}"
  if [[ -s "$out/status.json" ]]; then echo "exists: $out"; continue; fi
  "$PART_PYTHON" -u -m long_horizon.evaluation.navigation "${args[@]}" || echo "nonzero exit: $out"
done
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--starts", type=int, default=40)
    p.add_argument("--seed", default="20261126")
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--extra-path", type=Path, required=True, help="diffusers for the simulator environment")
    p.add_argument("--methods", nargs="+", default=["astar", "navdp_pretrained", "navdp_finetuned"],
                   help="subset to run; navdp_finetuned uses --weights")
    p.add_argument("--finetuned-label", default="navdp_finetuned", help="result folder suffix for --weights")
    p.add_argument("--chunk", type=int, default=6)
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    found = cases(a.dataset, "development")
    order = sorted(found, key=lambda c: hashlib.sha256(f"{a.seed}:{c}".encode()).hexdigest())[:a.starts]
    methods = dict(astar=["--method", "astar"],
                   navdp_pretrained=["--method", "navdp", "--model-root", str(a.model_root)],
                   navdp_finetuned=["--method", "navdp", "--model-root", str(a.model_root), "--weights", str(a.weights)])
    methods = {(a.finetuned_label if m == "navdp_finetuned" else m): methods[m] for m in a.methods}
    episodes = [dict(case_id=c, method=m, args=["--case", str(found[c]), "--output", str(a.output.resolve() / f"{c}_{m}"), *extra])
                for m, extra in methods.items() for c in order]
    chunks = [list(range(i, min(i + a.chunk, len(episodes)))) for i in range(0, len(episodes), a.chunk)]
    a.run.mkdir(parents=True)
    (a.run / "logs").mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "tests")
    for package in ("long_horizon", "navigation_opening"):
        shutil.copytree(root / package, a.run / "source" / package, ignore=ignore)
    for name in ("MolmoBot", "molmospaces"):
        (a.run / "source" / name).symlink_to((root / name).resolve(), target_is_directory=True)
    (a.run / "worker.sh").write_text(WORKER)
    plan = dict(purpose="navigation-only rollouts", partition="development", selection=f"sha256('{a.seed}:case') order",
                methods=list(methods), weights=str(a.weights), episodes=episodes, chunks=chunks)
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    a.output.mkdir(parents=True, exist_ok=True)
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
               "--constraint=a16|a4000|a4500|rtx_4000_ada|rtx_5080|a40|a100_40gb|a100_80gb|h100_94gb",
               "--cpus-per-task=8", "--mem=48G", "--time=06:00:00", "--no-requeue", f"--array=0-{len(chunks)-1}%12",
               f"--export=ALL,LH_RUN={a.run.resolve()},LH_EXTRA_PATH={a.extra_path.resolve()}", "--job-name=lh-nav-eval",
               "--output=" + str(a.run.resolve() / "logs/%A_%a.out"), "--error=" + str(a.run.resolve() / "logs/%A_%a.err"),
               str(a.run.resolve() / "worker.sh")]
    if a.submit:
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        (a.run / "jobs.json").write_text(json.dumps(dict(array=job, episodes=len(episodes))) + "\n")
        print("submitted", job)
    print(json.dumps(dict(episodes=len(episodes), chunks=len(chunks))))


if __name__ == "__main__":
    main()
