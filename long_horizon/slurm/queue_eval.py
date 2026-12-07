"""Freeze source and submit live evaluation episodes for one supervisor arm.

Each array task runs a chunk of starts on one GPU. Qwen arms start a localhost
model server inside the same job, so the base model and an adapter are served
the same way and differ only in the adapter.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from .queue import cases, perturbation

WORKER = r'''#!/usr/bin/env bash
set -uo pipefail
ulimit -c 0
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="$LH_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces${LH_EPISODE_EXTRA_PATH:+:$LH_EPISODE_EXTRA_PATH}" PYTHONUNBUFFERED=1
cd "$LH_RUN/source"
T=$SLURM_ARRAY_TASK_ID
extra=()
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
serve_gpu="${gpus[0]:-}"
if [[ ${#gpus[@]} -eq 2 ]]; then
  serve_gpu="${gpus[1]}"
  export CUDA_VISIBLE_DEVICES="${gpus[0]}"
fi
if [[ -n "${LH_PREP:-}" ]]; then
  S="$LH_RUN/servers/${SLURM_ARRAY_JOB_ID}_$T"
  CUDA_VISIBLE_DEVICES="$serve_gpu" PYTHONPATH="$LH_RUN/source${LH_EXTRA_PATH:+:$LH_EXTRA_PATH}" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    "$PART_POLICY_STORE/envs/planner-vlm-20261121/bin/python" -u -m long_horizon.supervisor.serve \
    --model-preparation "$LH_PREP" ${LH_ADAPTER:+--adapter "$LH_ADAPTER"} ${LH_THRESHOLD:+--threshold "$LH_THRESHOLD"} ${LH_FINISH_THRESHOLD:+--finish-threshold "$LH_FINISH_THRESHOLD"} --output "$S" > "$S.log" 2>&1 &
  server=$!
  trap 'kill $server 2>/dev/null' EXIT
  for i in $(seq 3000); do  # two servers loading on one node can take over 20 min
    [[ -s "$S/ready.json" ]] && break
    kill -0 $server 2>/dev/null || { echo "model server exited"; exit 1; }
    sleep 1
  done
  [[ -s "$S/ready.json" ]] || { echo "model server not ready"; exit 1; }
  read -r port name < <("$PART_PYTHON" -c 'import json,sys;r=json.load(open(sys.argv[1]));print(r["port"],r["model"])' "$S/ready.json")
  extra=(--model "$name" --base-url "http://127.0.0.1:$port/v1")
fi
count=$("$PART_PYTHON" -c 'import json,os;print(len(json.load(open(os.environ["LH_RUN"]+"/plan.json"))["chunks"][int(os.environ["SLURM_ARRAY_TASK_ID"])]))')
failed=0
for ((e=0; e<count; e++)); do
  mapfile -t args < <("$PART_PYTHON" -c 'import json,os,sys;r=json.load(open(os.environ["LH_RUN"]+"/plan.json"));print("\n".join(r["episodes"][r["chunks"][int(os.environ["SLURM_ARRAY_TASK_ID"])][int(sys.argv[1])]]["args"]))' "$e")
  out=""; for ((k=0; k<${#args[@]}-1; k++)); do [[ "${args[k]}" == "--output" ]] && out="${args[k+1]}"; done
  if [[ -s "$out/status.json" ]]; then echo "exists: $out"; continue; fi
  "$PART_PYTHON" -u -m long_horizon run "${args[@]}" "${extra[@]}" || failed=$((failed+1))
done
echo "episodes with a nonzero exit: $failed"
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="folder that receives one subfolder per episode")
    p.add_argument("--partition", choices=("calibration", "development", "train", "new_train"), default="development")
    p.add_argument("--arm", choices=("schedule", "teacher", "qwen"), required=True)
    p.add_argument("--label", required=True, help="arm name in results, e.g. qwen4b_base")
    p.add_argument("--starts", type=int, required=True)
    p.add_argument("--perturb", choices=("none", "offset"), default="none",
                   help="offset: the first navigation parks at a wrong pose, drawn per start as in collection")
    p.add_argument("--seed", default="20261126")
    p.add_argument("--model-preparation", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--extra-path", type=Path)
    p.add_argument("--threshold", type=float, help="gate open/finish/recover/stop on this probability")
    p.add_argument("--finish-threshold", type=float, help="separate gate for finish")
    p.add_argument("--gpus", type=int, default=1, help="2: model server and episode on separate small GPUs")
    p.add_argument("--arrival-handoff", action="store_true", help="navigation arrival starts opening (qwen arm)")
    p.add_argument("--navigation", choices=("astar", "navdp"), default="astar")
    p.add_argument("--navdp-model-root", type=Path, help="pinned NavDP download (--navigation navdp)")
    p.add_argument("--navdp-extra-path", type=Path, help="diffusers overlay for the episode process (--navigation navdp)")
    p.add_argument("--navdp-no-align", action="store_true", help="NavDP without the final oracle-pose alignment")
    p.add_argument("--navdp-align", choices=("approach", "none", "handle", "learned"), help="final NavDP alignment mode")
    p.add_argument("--handle-locator", type=Path, help="locator.pt for --navdp-align learned")
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--concurrent", type=int, default=10)
    p.add_argument("--time", default="06:00:00")
    p.add_argument("--constraint", default="a40|a100_40gb|a100_80gb|h100_94gb")
    p.add_argument("--mem", default="64G")
    p.add_argument("--dependency")
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    if a.navigation == "navdp" and not (a.navdp_model_root and a.navdp_extra_path):
        raise SystemExit("--navigation navdp needs --navdp-model-root and --navdp-extra-path")
    if (a.arm == "qwen") != bool(a.model_preparation):
        raise SystemExit("A model is required for, and only for, the qwen arm")
    root = Path(__file__).resolve().parents[2]
    store = Path(os.environ["PART_POLICY_STORE"])
    found = cases(a.dataset, a.partition)
    # The same seed gives every arm the same starts in the same order.
    order = sorted(found, key=lambda c: hashlib.sha256(f"{a.seed}:{c}".encode()).hexdigest())[:a.starts]
    checkpoint = store / "artifacts/models/pretrained/molmobot_rby1_multitask"
    episodes = [dict(case_id=c, args=list(map(str, ["--case", found[c], "--checkpoint", checkpoint, "--arm", a.arm,
                                                     "--output", a.output.resolve() / f"{c}_{a.label}"]
                                         + (["--arrival-handoff"] if a.arrival_handoff else [])
                                         + (["--navigation", "navdp", "--navdp-model-root", a.navdp_model_root.resolve()]
                                            if a.navigation == "navdp" else [])
                                         + (["--navdp-no-align"] if a.navdp_no_align else [])
                                         + (["--navdp-align", a.navdp_align] if a.navdp_align else [])
                                         + (["--handle-locator", a.handle_locator.resolve()] if a.handle_locator else [])
                                         + (["--perturb", "offset", *perturbation(c, "offset", a.seed)]
                                            if a.perturb == "offset" else []))))
                for c in order]
    chunks = [list(range(i, min(i + a.chunk, len(episodes)))) for i in range(0, len(episodes), a.chunk)]
    a.run.mkdir(parents=True)
    (a.run / "logs").mkdir()
    (a.run / "servers").mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "tests")
    for package in ("long_horizon", "navigation_opening"):
        shutil.copytree(root / package, a.run / "source" / package, ignore=ignore)
    for name in ("MolmoBot", "molmospaces"):
        # The runner verifies these pinned commits from inside the frozen source.
        (a.run / "source" / name).symlink_to((root / name).resolve(), target_is_directory=True)
    (a.run / "worker.sh").write_text(WORKER)
    model = None
    if a.model_preparation:
        ready = json.loads(a.model_preparation.read_text())
        model = dict(repo=ready["repo"], revision=ready["revision"], preparation=str(a.model_preparation.resolve()),
                     adapter=str(a.adapter.resolve()) if a.adapter else None,
                     extra_path=str(a.extra_path.resolve()) if a.extra_path else None, threshold=a.threshold, finish_threshold=a.finish_threshold)
    plan = dict(purpose="live evaluation", partition=a.partition, label=a.label, arm=a.arm, model=model, perturb=a.perturb, arrival_handoff=a.arrival_handoff,
                decision="constrained command scoring" if model else "scripted",
                available_starts=len(found), selection=f"sha256('{a.seed}:case') order, first {a.starts}",
                navigation=("NavDP pretrained (head RGB-D and goal pose, no map)"
                            + ("; no final alignment, arrival = inside 0.5 m" if a.navdp_no_align else "")
                            + ("; final alignment: face the handle from 1.2-1.5 m (simulator handle position)"
                               if a.navdp_align == "handle" else "")
                            + (f"; final alignment: face the handle from 1.2-1.5 m (handle located by {a.handle_locator})"
                               if a.navdp_align == "learned" else "")
                            if a.navigation == "navdp"
                            else "assisted A* (oracle map, goal and pose)"), opening="pretrained MolmoBot",
                episodes=episodes, chunks=chunks)
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    a.output.mkdir(parents=True, exist_ok=True)
    env = "ALL,LH_RUN=" + str(a.run.resolve())
    if a.navigation == "navdp":
        env += ",LH_EPISODE_EXTRA_PATH=" + str(a.navdp_extra_path.resolve())
    if model:
        env += ",LH_PREP=" + model["preparation"]
        if model["adapter"]:
            env += ",LH_ADAPTER=" + model["adapter"]
        if model["extra_path"]:
            env += ",LH_EXTRA_PATH=" + model["extra_path"]
        if a.threshold is not None:
            env += f",LH_THRESHOLD={a.threshold}"
        if a.finish_threshold is not None:
            env += f",LH_FINISH_THRESHOLD={a.finish_threshold}"
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", f"--gres=gpu:{a.gpus}",
               "--constraint=" + a.constraint, "--cpus-per-task=8", "--mem=" + a.mem, "--time=" + a.time,
               "--no-requeue", f"--array=0-{len(chunks)-1}%{a.concurrent}", "--export=" + env,
               *(["--dependency=" + a.dependency] if a.dependency else []),
               "--job-name=lh-eval-" + a.label, "--output=" + str(a.run.resolve() / "logs/%A_%a.out"),
               "--error=" + str(a.run.resolve() / "logs/%A_%a.err"), str(a.run.resolve() / "worker.sh")]
    if a.submit:
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        (a.run / "jobs.json").write_text(json.dumps(dict(array=job, chunks=len(chunks), episodes=len(episodes))) + "\n")
        print("submitted", job)
    print(json.dumps(dict(available=len(found), episodes=len(episodes), chunks=len(chunks))))


if __name__ == "__main__":
    main()
