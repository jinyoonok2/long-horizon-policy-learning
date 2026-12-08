"""Stop check that every task of a chained wave runs before its house (PROJECT_PLAN decision 8).

Waves are queued in Slurm one after another (each array depends on the previous one), so generation goes on
while nobody watches. Before simulating, each task checks, in order:

1. the stop file ``$PART_BASELINE_ROOT/recordings/STOP_CHAIN_WAVES`` (written by this check, or by hand);
2. the previous run of the chain (plan ``guard.previous``): too many houses without a finished summary, or
   too few successful chains, writes the stop file;
3. the total so far: successful chains plus salvage segments over ``guard.count_datasets``; at
   ``guard.stop_at_total_successes`` or more, writes the stop file.

It also writes the previous run's salvage manifest (chain_data.salvage) if missing. Exit code 3 = stop (the
worker then ends without simulating), 0 = go on.

  python -m chain_data.guard --plan recordings/<run>/plan.json
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

STOP = 3


def run_health(store: Path, name: str) -> dict:
    plan = json.loads((store / "recordings" / name / "plan.json").read_text())
    dataset = store / "datasets" / name
    summaries = [json.loads(p.read_text()) for p in dataset.glob("house_*/pilot_summary.json")]
    finished = sum(s.get("status") == "finished" for s in summaries)
    trials = [json.loads(p.read_text()) for p in dataset.glob("house_*/chain_records/house_*/trial_*.json")]
    by_template = {}
    for t in trials:
        chains, wins = by_template.get(t.get("chain_template") or "navigate>open_door>navigate>pick", (0, 0))
        by_template[t.get("chain_template") or "navigate>open_door>navigate>pick"] = (chains + 1,
                                                                                       wins + bool(t["success"]))
    return dict(houses=len(plan["houses"]), finished=finished, chains=len(trials),
                successes=sum(bool(t["success"]) for t in trials), by_template=by_template)


def dataset_successes(dataset: Path) -> tuple[int, int]:
    trials = sum(bool(json.loads(p.read_text())["success"])
                 for p in dataset.glob("house_*/chain_records/house_*/trial_*.json"))
    salvage = dataset / "salvage.json"
    segments = json.loads(salvage.read_text())["segments"] if salvage.exists() else 0
    return trials, segments


def write_salvage(dataset: Path) -> None:
    from chain_data.salvage import segments

    if (dataset / "salvage.json").exists():
        return
    found, rejected = segments(dataset, 0.10)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), dataset=dataset.name,
               template="navigate>open_door>navigate", max_approach_error_m=0.10, segments=len(found),
               rejected=rejected, note="written by chain_data.guard after the run finished", items=found)
    tmp = dataset / f"salvage.json.tmp{os.getpid()}"
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    tmp.replace(dataset / "salvage.json")


def check(plan: dict, store: Path) -> tuple[bool, str]:
    guard = plan.get("guard") or {}
    stop_file = store / "recordings" / "STOP_CHAIN_WAVES"
    if stop_file.exists():
        return False, "stop file: " + stop_file.read_text().strip()

    def stop(reason: str) -> tuple[bool, str]:
        stop_file.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} before {plan.get('name')}: {reason}\n")
        return False, reason

    previous = guard.get("previous")
    if previous:
        health = run_health(store, previous)
        if health["houses"] - health["finished"] > guard.get("max_unfinished_house_fraction", 0.10) * health["houses"]:
            return stop(f"{previous}: only {health['finished']} of {health['houses']} houses finished")
        rate = health["successes"] / max(health["chains"], 1)
        if rate < guard.get("min_success_rate", 0.15):
            return stop(f"{previous}: success rate {rate:.2f} ({health['successes']}/{health['chains']})")
        for template, minimum in (guard.get("min_success_rate_by_template") or {}).items():
            chains, wins = health["by_template"].get(template, (0, 0))
            if chains == 0 or wins / chains < minimum:
                return stop(f"{previous}: {template} success {wins}/{chains} below {minimum}")
        write_salvage(store / "datasets" / previous)
    target = guard.get("stop_at_total_successes")
    if target:
        total = 0
        for name in guard.get("count_datasets", []):
            dataset = store / "datasets" / name
            if dataset.exists():
                total += sum(dataset_successes(dataset))
        if total >= target:
            return stop(f"target reached: {total} successful chains and segments >= {target}")
        return True, f"total so far {total} < {target}"
    return True, "no target"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    go, reason = check(plan, Path(os.environ["PART_BASELINE_ROOT"]))
    print(f"[guard] {'go' if go else 'STOP'}: {reason}", flush=True)
    return 0 if go else STOP


if __name__ == "__main__":
    sys.exit(main())
