"""Combine demonstration and live rows into one frozen training index."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from ..core.contracts import CONTINUE, FINISH
from ..tasks import TASKS
from .build import episode_rows, lines

OPENING_ONLY = ("lrl_rollouts", "molmobot_demos")
FOLDER_ARMS = dict(live="live", induced="induced", corrections="corrections")


def live_rows(root, task, allowed=None):
    split = json.loads((root / "split.json").read_text())
    houses = {h: p for p in ("train", "calibration") for h in split["pap"][p]}
    houses.update({h: "train" for h in split["pap"].get("new_train", [])})
    rows, report = [], Counter()
    for kind in FOLDER_ARMS:
        for folder in sorted((root / "episodes" / kind).glob("*")):
            if allowed is not None and f"{kind}/{folder.name}" not in allowed:
                report[kind + ":not_in_episode_list"] += 1
                continue
            status = folder / "status.json"
            if not status.exists() or json.loads(status.read_text())["state"] != "complete":
                report[kind + ":technical_or_incomplete"] += 1
                continue
            house = json.loads((folder / "receipt.json").read_text())["house"]
            if house not in houses:
                raise ValueError("Held-out house in training episodes: " + str(folder))
            found, dropped = episode_rows(folder, task, houses[house], origin=kind)
            prefix = folder.relative_to(root) / "inputs"
            for r in found:
                r["house"] = f"pap_success270:{house}"
                for frame in r["inputs"]["observation_history"]:
                    frame["cameras"] = {k: str(prefix / v) for k, v in frame["cameras"].items()}
            rows += found
            report[kind + ":episodes"] += 1
            report.update({kind + ":dropped:" + k: v for k, v in dropped.items()})
    return rows, report


def limit_per_episode(rows, limit, commands):
    """Keep at most `limit` rows per episode and command, spread evenly over time."""
    groups, kept = defaultdict(list), []
    for r in rows:
        if r["target"]["command"] in commands:
            groups[r["origin"], r["episode"], r["target"]["command"]].append(r)
        else:
            kept.append(r)
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: r["query"])
        n = min(limit, len(g))
        kept += [g[round(i * (len(g) - 1) / max(1, n - 1))] for i in range(n)]
    return kept


def choose(rows, caps, continue_cap, seed):
    """Cap each command, sharing the cap evenly across origins, then episodes."""
    result = []
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["target"]["command"]][r["origin"]].append(r)
    for command, origins in sorted(by.items()):
        budget = continue_cap if command == CONTINUE else caps
        pools = []
        for origin, items in sorted(origins.items()):
            episodes = defaultdict(list)
            for r in items:
                episodes[r["episode"]].append(r)
            rng = random.Random(f"{seed}:{command}:{origin}")
            for e in episodes.values():
                rng.shuffle(e)
            order = sorted(episodes)
            rng.shuffle(order)
            # Round-robin over episodes so long runs cannot dominate.
            pools.append([episodes[e][i] for i in range(max(map(len, episodes.values())))
                          for e in order if i < len(episodes[e])])
        pools.sort(key=len)
        for n, pool in enumerate(pools):
            take = min(len(pool), budget // (len(pools) - n))
            result += pool[:take]
            budget -= take
    return result


def limit_opening_only(rows, share):
    """Trim opening-only continue/finish rows to `share` of the mix; failures are always kept."""
    other = [r for r in rows if r["origin"] not in OPENING_ONLY]
    kept = [r for r in rows if r["origin"] in OPENING_ONLY and r["target"]["command"] not in (CONTINUE, FINISH)]
    pool = [r for r in rows if r["origin"] in OPENING_ONLY and r["target"]["command"] in (CONTINUE, FINISH)]
    room = max(0, int(len(other) * share / (1 - share)) - len(kept))
    if len(pool) <= room:
        return rows
    # Keep the command balance; rows arrive round-robin by episode, so a prefix stays diverse.
    groups = defaultdict(list)
    for r in pool:
        groups[r["origin"], r["target"]["command"]].append(r)
    trimmed = [r for _, g in sorted(groups.items()) for r in g[:room * len(g) // len(pool)]]
    return other + kept + trimmed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--demos-only", action="store_true", help="ignore live and induced episodes")
    p.add_argument("--continue-cap", type=int, default=5000)
    p.add_argument("--command-cap", type=int, default=1500)
    p.add_argument("--calibration-cap", type=int, default=800)
    p.add_argument("--opening-only-share", type=float, help="maximum training share of opening-only recordings")
    p.add_argument("--episode-limit", type=int, help="maximum recover or stop rows per episode")
    p.add_argument("--episode-list", type=Path, help="only these episodes (kind/name per line), e.g. fully copied ones")
    a = p.parse_args()
    if a.opening_only_share is not None and not 0 < a.opening_only_share < 1:
        raise ValueError("Opening-only share must be between 0 and 1")
    if a.episode_limit is not None and a.episode_limit < 1:
        raise ValueError("Episode limit must be positive")
    if a.output.exists():
        raise FileExistsError(a.output)
    task = TASKS["nav_open_door"]
    allowed = set(a.episode_list.read_text().split()) if a.episode_list else None
    rows, report = ([], Counter(demos_only=1)) if a.demos_only else live_rows(a.root, task, allowed)
    for path in sorted((a.root / "demos").glob("*rows.jsonl")):
        rows += lines(path)
    split = json.loads((a.root / "split.json").read_text())
    held = ({f"pap_success270:{h}" for h in split["pap"]["development"]}
            | {f"lrl601:{h}" for h in split["lrl"]["development"]})
    if held & {str(r["house"]) for r in rows}:
        raise ValueError("Held-out development house in training rows")
    # Some recorded rollout houses only choose checkpoints; they are never trained on.
    calibration = {f"lrl601:{h}" for h in split["lrl"].get("calibration_rollouts", [])}
    for r in rows:
        if r["house"] in calibration:
            r["partition"] = "calibration"
    parts = {k: [r for r in rows if r["partition"] == k] for k in ("train", "calibration")}
    if {r["house"] for r in parts["train"]} & {r["house"] for r in parts["calibration"]}:
        raise ValueError("House overlap")
    if a.episode_limit is not None:
        parts = {k: limit_per_episode(v, a.episode_limit, ("recover", "stop")) for k, v in parts.items()}
    chosen = dict(train=choose(parts["train"], a.command_cap, a.continue_cap, 20261124),
                  calibration=choose(parts["calibration"], a.calibration_cap // 6, a.calibration_cap // 2, 20261124))
    if a.opening_only_share is not None:
        chosen["train"] = limit_opening_only(chosen["train"], a.opening_only_share)
    a.output.mkdir(parents=True)
    hashes = {}
    for name, values in chosen.items():
        text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in values)
        (a.output / f"{name}.jsonl").write_text(text)
        hashes[f"{name}.jsonl"] = hashlib.sha256(text.encode()).hexdigest()
    manifest = dict(state="ready", task=task.name, root=str(a.root.resolve()), files_sha256=hashes, collection=dict(report),
                    counts={n: {o: dict(Counter(r["target"]["command"] for r in v if r["origin"] == o))
                                for o in sorted({r["origin"] for r in v})} for n, v in chosen.items()},
                    houses={n: len({r["house"] for r in v}) for n, v in chosen.items()},
                    options=dict(episode_limit=a.episode_limit, opening_only_share=a.opening_only_share,
                                 command_cap=a.command_cap, continue_cap=a.continue_cap, calibration_cap=a.calibration_cap,
                                 episode_list=str(a.episode_list) if a.episode_list else None,
                                 episode_list_sha256=hashlib.sha256(a.episode_list.read_bytes()).hexdigest() if a.episode_list else None))
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
