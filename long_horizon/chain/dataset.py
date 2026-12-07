"""Training index for nav_open_pick: converted nav_open_door rows plus labelled chain episodes.

Door rows (navigate / open / recover / stop) come from a frozen nav_open_door dataset. Only three things change:
the task name, the goal text (the door instruction plus ", go through, and pick up the X"), and the door-open
command, which becomes `traverse`. Chain episodes add the traverse and pick decisions.

    python -m long_horizon.chain.dataset --door artifacts/prepared/long_horizon/long_horizon_02 \
        --chain datasets/long_horizon/chain_01/episodes --cases datasets/long_horizon/chain_01/cases_v4 --output OUT
"""
import argparse
from collections import Counter, defaultdict
import copy
import glob
import hashlib
import json
from pathlib import Path
import random
from ..dataset.build import episode_rows, lines
from ..dataset.mix import choose
from ..tasks import TASKS

SPLIT = Path("/bigtemp/xna8aw/long-horizon-policy-learning/datasets/long_horizon/long_horizon_01/split.json")
ARMS = ("teacher", "offset")


def house_objects(cases):
    """Pick-object words of every ready chain case, keyed by house index."""
    found = defaultdict(list)
    for path in sorted(glob.glob(str(Path(cases) / "*/chain.json"))):
        chain = json.loads(Path(path).read_text())
        if chain.get("state") == "ready":
            case = json.loads(Path(chain["source_case"]).read_text())
            found[str(case.get("house_index", case.get("house")))].append(chain["object_words"])
    return found


def goal_text(door_instruction, words):
    return f"{door_instruction}, go through, and pick up the {words}", f"the door, then the {words}"


def convert_door(rows, objects, everyday, task, seed):
    """Door rows as nav_open_pick rows; the object is the house's chain object when one exists."""
    out = []
    for r in rows:
        r = copy.deepcopy(r)
        house = r["house"].split(":")[-1]
        rng = random.Random(f"{seed}:{r['episode']}")
        words = rng.choice(objects.get(house) or everyday)
        packet = r["inputs"]
        packet["task"] = task.name
        packet["instruction"], packet["target_description"] = goal_text(packet["instruction"], words)
        if r["target"]["command"] == "finish":
            r["target"] = dict(command="traverse")
            r["label_reason"] = "door_open"
        r["task"] = task.name
        r["origin"] = "door_" + r["origin"]
        for frame in packet["observation_history"]:
            frame["cameras"] = {k: "door/" + v for k, v in frame["cameras"].items()}
        out.append(r)
    return out


def chain_rows(root, task, held_out):
    rows, report = [], Counter()
    for arm in ARMS:
        for folder in sorted((Path(root) / arm).glob("*")):
            status = folder / "status.json"
            if not status.exists() or json.loads(status.read_text())["state"] != "complete":
                report[arm + ":technical_or_incomplete"] += 1
                continue
            house = json.loads((folder / "receipt.json").read_text())["house"]
            if house in held_out:
                raise ValueError("Held-out house in chain episodes: " + str(folder))
            found, dropped = episode_rows(folder, task, "train", origin="chain_" + arm)
            prefix = Path("chain") / arm / folder.name / "inputs"
            for r in found:
                r["house"] = f"pap_success270:{house}"
                for frame in r["inputs"]["observation_history"]:
                    frame["cameras"] = {k: str(prefix / v) for k, v in frame["cameras"].items()}
            rows += found
            report[arm + ":episodes"] += 1
            report.update({arm + ":dropped:" + k: v for k, v in dropped.items()})
    return rows, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--door", type=Path, required=True, help="frozen nav_open_door dataset (train/calibration.jsonl)")
    p.add_argument("--chain", type=Path, required=True, help="chain episode root with teacher/ and offset/")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--door-continue", type=int, default=5000, help="door `continue` rows kept for training")
    p.add_argument("--chain-continue", type=int, default=5000)
    p.add_argument("--door-command-cap", type=int, help="door rows kept per non-continue command")
    p.add_argument("--chain-command-cap", type=int, default=3000)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--pick-demos", type=Path, help="rows.jsonl from long_horizon.chain.pick_demos (train only)")
    p.add_argument("--pick-demo-continue", type=int, default=2000)
    p.add_argument("--calibration-houses", type=float, default=.1,
                   help="share of chain-episode houses held out for checkpoint selection (their door rows move too)")
    p.add_argument("--calibration-continue", type=int, default=500)
    p.add_argument("--calibration-command-cap", type=int, default=150)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    task = TASKS["nav_open_pick"]
    door_manifest = json.loads((a.door / "manifest.json").read_text())
    split = json.loads(SPLIT.read_text())
    held_out = set(split["pap"]["development"]) | set(split["pap"]["calibration"])
    objects = house_objects(a.cases)
    everyday = sorted({w for ws in objects.values() for w in ws})

    # The door study's calibration houses are chain evaluation houses now, so its calibration rows are dropped.
    # Checkpoints are selected on a share of chain-episode houses instead; their door rows move with them.
    found, report = chain_rows(a.chain, task, held_out)
    houses = sorted({r["house"] for r in found})
    random.Random(a.seed).shuffle(houses)
    calibration = set(houses[:max(1, round(a.calibration_houses * len(houses)))])
    door = convert_door(lines(a.door / "train.jsonl"), objects, everyday, task, a.seed)
    by_command = {}
    for r in door:
        by_command.setdefault(r["target"]["command"], []).append(r)
    door = []
    for command, rows in sorted(by_command.items()):
        random.Random(f"{a.seed}:{command}").shuffle(rows)
        door += rows[:a.door_continue if command == "continue" else (a.door_command_cap or len(rows))]
    for r in door + found:
        r["partition"] = "calibration" if r["house"] in calibration else "train"
    chain_train = [r for r in found if r["partition"] == "train"]
    parts = dict(train=[r for r in door if r["partition"] == "train"]
                 + choose(chain_train, a.chain_command_cap, a.chain_continue, a.seed),
                 calibration=choose([r for r in door + found if r["partition"] == "calibration"],
                                    a.calibration_command_cap, a.calibration_continue, a.seed))
    if a.pick_demos:
        demos = lines(a.pick_demos)
        # A share of the demonstration houses selects checkpoints, so `finish` after a pick is measured there.
        demo_houses = sorted({r["house"] for r in demos})
        random.Random(a.seed).shuffle(demo_houses)
        held = set(demo_houses[:max(1, round(a.calibration_houses * len(demo_houses)))])
        held_rows = [dict(r, partition="calibration") for r in demos if r["house"] in held]
        demos = [r for r in demos if r["house"] not in held]
        keep = [r for r in demos if r["target"]["command"] != "continue"]
        cont = [r for r in demos if r["target"]["command"] == "continue"]
        random.Random(a.seed).shuffle(cont)
        parts["train"] += keep + cont[:a.pick_demo_continue]
        parts["calibration"] += choose(held_rows, a.calibration_command_cap, a.calibration_continue // 5, a.seed)
        report["pick_demos:rows"] = len(demos) + len(held_rows)
    if {r["house"] for r in parts["train"]} & {r["house"] for r in parts["calibration"]}:
        raise ValueError("House overlap")

    # The root holds two links, door -> the door dataset's image root and chain -> the chain episode root.
    a.output.mkdir(parents=True)
    root = a.output / "root"
    root.mkdir()
    (root / "door").symlink_to(Path(door_manifest["root"]).resolve())
    (root / "chain").symlink_to(a.chain.resolve())
    hashes = {}
    for name, values in parts.items():
        random.Random(a.seed).shuffle(values)
        text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in values)
        (a.output / f"{name}.jsonl").write_text(text)
        hashes[f"{name}.jsonl"] = hashlib.sha256(text.encode()).hexdigest()
    manifest = dict(state="ready", task=task.name, root=str(root.resolve()), files_sha256=hashes,
                    door_dataset=str(a.door.resolve()), chain_root=str(a.chain.resolve()), collection=dict(report),
                    counts={n: {o: dict(Counter(r["target"]["command"] for r in v if r["origin"] == o))
                                for o in sorted({r["origin"] for r in v})} for n, v in parts.items()},
                    totals={n: dict(Counter(r["target"]["command"] for r in v)) for n, v in parts.items()},
                    houses={n: len({r["house"] for r in v}) for n, v in parts.items()},
                    calibration_houses=sorted(calibration),
                    pick_demos=str(a.pick_demos.resolve()) if a.pick_demos else None,
                    options=dict(door_continue=a.door_continue, chain_continue=a.chain_continue,
                                 pick_demo_continue=a.pick_demo_continue, door_command_cap=a.door_command_cap,
                                 chain_command_cap=a.chain_command_cap, seed=a.seed,
                                 calibration_houses=a.calibration_houses, calibration_continue=a.calibration_continue,
                                 calibration_command_cap=a.calibration_command_cap))
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(totals=manifest["totals"], collection=manifest["collection"]), indent=2))


if __name__ == "__main__":
    main()
