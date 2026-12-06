"""Navigate -> open door -> navigate -> pick: sampler check, Slurm pilot, summary (decision 6).

  python -m chain_data.pilot sample --houses 22 25        # CPU: sample chains, no rollout
  python -m chain_data.pilot plan --submit                # GPU array, one task per house
  python -m chain_data.pilot summary --date 20261205      # per-stage table from chain_records
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
# procthor-10k train houses whose scene assets are already in the cache (no download needed).
PILOT_HOUSES = [1, 3, 4, 6, 7, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 25, 26, 28, 30]
WORKER = r'''#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$BASELINE_REPO/env.sh"
# chain_data comes from the copy made at submission (run_dir/code); submodules from the worktree.
export PYTHONPATH="$PILOT_RUN/code:$BASELINE_REPO:$BASELINE_REPO/LRL_project:$PYTHONPATH" PYTHONUNBUFFERED=1
export RBY1_CUROBO_SERVER_URLS=local MUJOCO_EGL_DEVICE_ID=0
module load cuda/12.8.1 gcc/12.4.0
cd "$PILOT_RUN/code"
exec "$PART_PYTHON" -u -m chain_data.pilot run --plan "$PILOT_RUN/plan.json" --index "$SLURM_ARRAY_TASK_ID"
'''


def apply_overrides(config, overrides):
    """--set name=value (JSON value): a NavDoorPickChainConfig field, policy.<field> (ChainPolicyConfig) or
    sampler.<field> (NavDoorPickTaskSamplerConfig)."""
    for item in overrides or []:
        name, value = item.split("=", 1)
        value = json.loads(value)
        target, cls = config, type(config)
        if name.startswith("policy."):
            from chain_data.config import ChainPolicyConfig

            # policy_config is None without a GPU (plan runs on the login node): check the name only
            target, cls, name = config.policy_config, ChainPolicyConfig, name[len("policy."):]
        elif name.startswith("sampler."):
            target, name = config.task_sampler_config, name[len("sampler."):]
            cls = type(target)
        if name not in cls.model_fields:
            raise KeyError(f"unknown config field {item}")
        if target is not None:
            setattr(target, name, tuple(value) if isinstance(value, list) else value)


def make_config(houses, samples_per_house, output, seed=0, overrides=None):
    from chain_data.config import NavDoorPickChainConfig

    config_fields = [o for o in overrides or [] if not o.startswith(("policy.", "sampler."))]
    config = NavDoorPickChainConfig(**{o.split("=", 1)[0]: json.loads(o.split("=", 1)[1]) for o in config_fields})
    config.task_sampler_config.house_inds = list(houses)
    config.task_sampler_config.samples_per_house = samples_per_house
    config.num_workers = 1
    config.seed = seed
    config.data_split = "train"
    config.output_dir = Path(output)
    apply_overrides(config, [o for o in overrides or [] if o.startswith(("policy.", "sampler."))])
    return config


def sample(args):
    """Sample chains on CPU (no expert rollout) to check rooms, doors and pick targets."""
    import numpy as np

    from molmo_spaces.renderer import opengl_rendering

    # MolmoSpaces renders the occupancy map with device_id=None, which means CUDA device 0 if
    # torch sees a GPU and Apple CGL otherwise. On CPU nodes use EGL device 0 (Mesa) instead.
    original_init = opengl_rendering.MjOpenGLRenderer.__init__

    def cpu_init(self, *a, device_id=None, **kw):
        original_init(self, *a, device_id=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))
                      if device_id is None else device_id, **kw)

    opengl_rendering.MjOpenGLRenderer.__init__ = cpu_init
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = make_config(args.houses, args.n, output)
    if config.policy_config is None:
        # No GPU: the cuRobo experts cannot be configured. The sampler only needs the A* settings
        # (connectivity grid); without the pick expert there are no grasp collision bodies, so the
        # non-colliding grasp check is skipped here.
        from chain_data.config import ChainPolicyConfig

        config.policy_config = ChainPolicyConfig()
    print("policy config:", type(config.policy_config).__name__,
          "pick expert:", config.policy_config.pick_policy_config is not None)
    sampler = config.task_sampler_config.task_sampler_class(config)
    results = []
    for house in args.houses:
        for i in range(args.n):
            np.random.seed(1000 * house + i)
            row = dict(house=house, sample=i)
            started = time.time()
            try:
                task = sampler.sample_task(house_index=house)
                tc = task.config.task_config
                doors = {d: sampler.env.mj_datas[0].xpos[sampler.env.mj_model.body(d).id].copy()
                         for d in sampler.rooms.door_rooms if sampler.rooms.door_pair(d)}
                row.update(status="ok", instruction=task.get_task_description(), door=tc.door_body_name,
                           door_rooms=sampler.rooms.door_pair(tc.door_body_name), start_room=tc.start_room_type,
                           pick_room=tc.pick_room_type, object=tc.pickup_obj_name,
                           height=round(tc.pickup_obj_height_above_base, 3),
                           start=[round(v, 2) for v in tc.robot_base_pose[:3]],
                           approach=[round(v, 2) for v in tc.pick_approach_pose],
                           push=bool(task._is_pushing_door), frame_check=sampler.rooms.check_frame(doors))
            except Exception as error:  # report and continue with the next house
                import traceback
                row.update(status="failed", error=repr(error), traceback=traceback.format_exc()[-3000:])
            row["rejections"] = dict(sampler.rejections)
            row["seconds"] = round(time.time() - started, 1)
            print(json.dumps(row, default=str), flush=True)
            results.append(row)
    (output / "sample_check.json").write_text(json.dumps(results, indent=2, default=str) + "\n")


def git_state():
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    tree = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD^{tree}"], text=True).strip()
    subs = subprocess.check_output(["git", "-C", str(ROOT), "submodule", "status"], text=True)
    dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    return dict(head=head, tree=tree, submodules=subs.strip().splitlines(), dirty=dirty.strip().splitlines())


def run(args):
    from lrl_molmospaces_extensions.datagen.per_door_rollout_runner import PerDoorRolloutRunner

    plan = json.loads(args.plan.read_text())
    house = plan["houses"][args.index]
    output = Path(plan["output"]) / f"house_{house}"
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summary = dict(house=house, host=os.uname().nodename, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        import torch

        summary["gpu_name"] = torch.cuda.get_device_name(0)
        summary["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        config = make_config([house], plan["samples_per_house"], output, seed=plan["seed"] + house,
                             overrides=plan.get("overrides"))
        config.save_config()
        success, total = PerDoorRolloutRunner(config).run()
        summary.update(status="finished", success=success, total=total)
    except Exception as error:
        summary.update(status="failed", error=repr(error))
        raise
    finally:
        summary["seconds"] = round(time.time() - started, 1)
        (output / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def plan(args):
    store = Path(os.environ["PART_BASELINE_ROOT"])
    name = args.name or f"chain_pilot_{args.date}"
    run_dir = store / "recordings" / name
    output = store / "datasets" / name
    if run_dir.exists():
        raise FileExistsError(run_dir)
    houses = args.house_list or PILOT_HOUSES[: args.houses]
    make_config(houses[:1], 1, "/tmp/override_check", overrides=args.set)  # unknown fields fail here
    plan = dict(overrides=args.set or [], purpose="decision 6 pilot: chain feasibility, expert success per stage, time and disk per chain",
                template="navigate>open_door>navigate>pick", output=str(output), split="procthor-10k train",
                houses=houses, samples_per_house=args.samples_per_house, seed=args.seed, git=git_state())
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
               "--constraint=" + args.constraint, "--cpus-per-task=8", "--mem=" + args.mem, "--time=" + args.time,
               "--no-requeue", f"--array=0-{len(houses) - 1}%{args.parallel}", "--job-name=chain-pilot",
               f"--export=ALL,PILOT_RUN={run_dir},BASELINE_REPO={ROOT}",
               f"--output={run_dir}/logs/%A_%a.out", f"--error={run_dir}/logs/%A_%a.err", str(run_dir / "worker.sh")]
    if not args.submit:
        print(json.dumps(plan, indent=2))
        print(" ".join(command))
        return
    if any("chain_data" in line for line in plan["git"]["dirty"]):
        raise RuntimeError("commit chain_data before submitting: " + str(plan["git"]["dirty"]))
    (run_dir / "logs").mkdir(parents=True)
    shutil.copytree(ROOT / "chain_data", run_dir / "code" / "chain_data",
                    ignore=shutil.ignore_patterns("__pycache__"))
    plan["code"] = str(run_dir / "code")
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (run_dir / "worker.sh").write_text(WORKER)
    (run_dir / "worker.sh").chmod(0o755)
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    (run_dir / "jobs.json").write_text(json.dumps(dict(array=job, houses=houses)) + "\n")
    print("submitted", job, run_dir)


def summary(args):
    store = Path(os.environ["PART_BASELINE_ROOT"])
    output = store / "datasets" / (args.name or f"chain_pilot_{args.date}")
    trials = [json.loads(p.read_text()) for p in sorted(output.glob("house_*/chain_records/house_*/trial_*.json"))]
    sampling = [json.loads(p.read_text()) for p in sorted(output.glob("house_*/chain_records/house_*/sampling.json"))]
    houses = [json.loads(p.read_text()) for p in sorted(output.glob("house_*/pilot_summary.json"))]
    def outcome(t):
        chain = t.get("chain") or {}
        if t["success"]:
            return "success"
        stage = chain.get("failure_stage") or chain.get("stage_reached") or "unknown"
        return f"{stage}:{chain.get('failure_reason') or t['termination_reason']}"

    stages = Counter(outcome(t) for t in trials)
    reached = Counter((t.get("chain") or {}).get("stage_reached") for t in trials)
    rejections = Counter()
    for s in sampling:
        rejections.update(s["rejections"])
    disk = sum(p.stat().st_size for p in output.rglob("*") if p.suffix in (".h5", ".mp4"))  # frames are mp4
    # Done with the pick's hold test passed: counts chains whose final step released the object (before the
    # done-action fix, chain l) and agrees with "successes" after it.
    held = sum((t.get("chain") or {}).get("stage_reached") == "done" and not (t.get("chain") or {}).get("failure_stage")
               and bool(((t.get("chain") or {}).get("pick_result") or {}).get("lifted")) for t in trials)
    report = dict(houses_finished=sum(h["status"] == "finished" for h in houses), houses_reported=len(houses),
                  chains=len(trials), successes=sum(t["success"] for t in trials), successes_hold_test=held,
                  outcome=dict(stages),
                  stage_reached=dict(reached), sampling=dict(rejections),
                  steps=[t.get("steps") for t in trials], data_gb=round(disk / 1e9, 2),
                  mb_per_chain=round(disk / 1e6 / max(len(trials), 1), 1),
                  gpus=dict(Counter(h.get("gpu_name") for h in houses)),
                  house_hours=round(sum(h.get("seconds", 0) for h in houses) / 3600, 2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--houses", type=int, nargs="+", default=[22, 25])
    s.add_argument("--n", type=int, default=2)
    s.add_argument("--output", default=os.path.join(os.environ.get("PART_BASELINE_ROOT", "/tmp"), "scratch",
                                                    "chain_sample_check"))
    p = sub.add_parser("plan")
    p.add_argument("--date", default=time.strftime("%Y%m%d"))
    p.add_argument("--name", default=None, help="run name (default chain_pilot_<date>)")
    p.add_argument("--houses", type=int, default=20)
    p.add_argument("--house-list", type=int, nargs="+", default=None, help="explicit houses instead of the first N")
    p.add_argument("--set", action="append", default=None, help="config override name=json_value; policy.<f> for policy")
    p.add_argument("--samples-per-house", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--constraint", default="a40|a100_40gb|a100_80gb|h100_94gb|rtx_4000_ada|a4000|a16")  # not rtx_6000: lotus (Turing) has no cuRobo kernels
    p.add_argument("--mem", default="128G")
    p.add_argument("--time", default="06:00:00")
    p.add_argument("--parallel", type=int, default=10)
    p.add_argument("--submit", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--index", type=int, required=True)
    m = sub.add_parser("summary")
    m.add_argument("--date", default=time.strftime("%Y%m%d"))
    m.add_argument("--name", default=None)
    args = parser.parse_args()
    {"sample": sample, "plan": plan, "run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()
