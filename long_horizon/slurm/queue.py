"""Freeze source, choose starts by house split, and submit an episode array."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

WORKER = r'''#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$LH_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces" PYTHONUNBUFFERED=1
module load cuda/12.8.1 gcc/12.4.0
cd "$LH_RUN/source"
mapfile -t args < <("$PART_PYTHON" -c 'import json,os;r=json.load(open(os.environ["LH_RUN"]+"/plan.json"))["episodes"][int(os.environ["SLURM_ARRAY_TASK_ID"])];print("\n".join(map(str,r["args"])))')
exec "$PART_PYTHON" -u -m long_horizon run "${args[@]}"
'''


def cases(dataset, partition):
    split = json.loads((dataset / "split.json").read_text())
    if partition == "new_train":
        houses = set(split["pap"]["new_train"])
        return {path.parts[-3]: path.resolve() for path in sorted((dataset / "starts").glob("*/mission/case.json"))
                if int(path.parts[-3].split("_")[-1]) in houses}
    wanted, found = set(split["pap"]["cases"][partition]), {}
    for source in ("pap_starts_000_199", "pap_starts_200_399"):
        for path in sorted((dataset / "sources" / source).glob("*/inputs/mission/case.json")):
            if path.parts[-4] in wanted:
                found[path.parts[-4]] = path.resolve()
    return found


def perturbation(case_id, arm, seed):
    """Per-episode failure settings, drawn from identity only."""
    rng = random.Random(f"{seed}:{arm}:{case_id}")
    if arm == "early":
        return ["--early-distance", round(rng.uniform(.6, 1.8), 2)]
    if arm == "offset":
        sign = lambda: rng.choice((-1, 1))
        return ["--goal-offset", round(-rng.uniform(.3, .6), 2), round(sign() * rng.uniform(.25, .45), 2),
                round(sign() * rng.uniform(.4, .8), 2)]
    return []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="folder that receives one subfolder per episode")
    p.add_argument("--partition", choices=("train", "calibration", "development", "new_train"), required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--starts", type=int, required=True)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", default="20261124")
    p.add_argument("--concurrent", type=int, default=4)
    p.add_argument("--time", default="01:30:00")
    p.add_argument("--constraint", default="a40|a100_40gb|a100_80gb|h100_94gb")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--mem", default="64G")
    p.add_argument("--each-arm", action="store_true", help="every selected start gets every arm (default: arms alternate)")
    p.add_argument("--missing-only", action="store_true", help="skip episodes whose output folder already exists")
    p.add_argument("--suffix", default="", help="output name suffix for a further draw with another --seed, e.g. _s2")
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    store = Path(os.environ["PART_POLICY_STORE"])
    found = cases(a.dataset, a.partition)
    # Order by hash of identity only, never by any recorded outcome.
    order = sorted(found, key=lambda c: hashlib.sha256(f"{a.seed}:{c}".encode()).hexdigest())[a.skip:a.skip + a.starts]
    checkpoint = store / "artifacts/models/pretrained/molmobot_rby1_multitask"
    pairs = [(c, arm) for c in order for arm in a.arms] if a.each_arm else \
        [(c, a.arms[i % len(a.arms)]) for i, c in enumerate(order)]
    if a.missing_only:
        pairs = [(c, arm) for c, arm in pairs if not (a.output / f"{c}_{arm}{a.suffix}").exists()]
    episodes = [dict(case_id=c, arm=arm, args=[
        "--case", found[c], "--checkpoint", checkpoint, "--arm", arm,
        "--output", a.output.resolve() / f"{c}_{arm}{a.suffix}", *perturbation(c, arm, a.seed)]) for c, arm in pairs]
    a.run.mkdir(parents=True)
    (a.run / "logs").mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "tests")
    for package in ("long_horizon", "navigation_opening"):
        shutil.copytree(root / package, a.run / "source" / package, ignore=ignore)
    for name in ("MolmoBot", "molmospaces"):
        (a.run / "source" / name).symlink_to((root / name).resolve(), target_is_directory=True)
    (a.run / "worker.sh").write_text(WORKER)
    plan = dict(partition=a.partition, available_starts=len(found), selection="hash order of case id",
                episodes=[dict(e, args=list(map(str, e["args"]))) for e in episodes])
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    a.output.mkdir(parents=True, exist_ok=True)
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
               "--constraint=" + a.constraint, f"--cpus-per-task={a.cpus}", "--mem=" + a.mem,
               "--time=" + a.time, "--no-requeue", f"--array=0-{len(episodes)-1}%{a.concurrent}",
               "--export=ALL,LH_RUN=" + str(a.run.resolve()), "--job-name=lh-episodes",
               "--output=" + str(a.run.resolve() / "logs/%A_%a.out"), "--error=" + str(a.run.resolve() / "logs/%A_%a.err"),
               str(a.run.resolve() / "worker.sh")]
    if a.submit:
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        (a.run / "jobs.json").write_text(json.dumps(dict(array=job, episodes=len(episodes))) + "\n")
        print("submitted", job)
    print(json.dumps(dict(available=len(found), episodes=[(e["case_id"], e["arm"]) for e in episodes])))


if __name__ == "__main__":
    main()
