"""Episode-type table over the chain datasets (read-only): chains by group, template, retry and outcome.

Groups: `main` = the datasets the main-data guard counted (recordings/chain_wave7_20261208/plan.json
`guard.count_datasets`); `recovery` = the two recovery waves; `retry_pilots` = the two retry pilots (tests, not
training data). A chain is a "retry chain" when one of its `chain.attempts` was retried. Salvage segments are the
`salvage.json` entries of the main datasets. "Pre head-depth fix" = records without `head_depth_format`
(head depth kept only 0.05-0.55 m, decision 10).

    python -m chain_data.table [--json OUT]
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
GROUPS = {
    "recovery": ["chain_recovery_20261211", "chain_recovery2_20261212"],
    "retry_pilots": ["chain_retry_pilot_20261209", "chain_retry_pilot2_20261211"],
}
SHORT = {"navigate>open_door>navigate>pick": "door", "navigate>pick": "navpick"}


def main_datasets() -> list[str]:
    plan = json.loads((STORE / "recordings/chain_wave7_20261208/plan.json").read_text())
    return [d for d in plan["guard"]["count_datasets"] if (STORE / "datasets" / d).is_dir()]


def count(datasets: list[str]) -> Counter:
    c = Counter()
    for name in datasets:
        dataset = STORE / "datasets" / name
        for path in dataset.glob("house_*/chain_records/house_*/trial_*.json"):
            r = json.loads(path.read_text())
            if not r.get("h5_saved"):
                c["not_saved"] += 1
                continue
            retried = any(a.get("retried") for a in (r["chain"].get("attempts") or []))
            outcome = "ok" if r["success"] else "fail"
            template = r.get("chain_template") or "navigate>open_door>navigate>pick"  # wave 1 predates templates
            kind = SHORT.get(template, template)
            c[("retry" if retried else "no_retry", kind, outcome)] += 1
            if "head_depth_format" not in r:
                c[("pre_fix", outcome)] += 1
        salvage = dataset / "salvage.json"
        if salvage.exists():
            c["segments"] += int(json.loads(salvage.read_text())["segments"])
    return c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    groups = dict(main=main_datasets(), **GROUPS)
    table = {}
    for group, datasets in groups.items():
        c = count(datasets)
        table[group] = {" ".join(k) if isinstance(k, tuple) else k: v for k, v in sorted(c.items(), key=str)}
        print(f"== {group} ({len(datasets)} datasets)")
        for key, value in table[group].items():
            print(f"  {key:28s} {value}")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(groups=groups, table=table), indent=1) + "\n")


if __name__ == "__main__":
    main()
