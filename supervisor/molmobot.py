"""Supervisor examples from recorded MolmoBot runs of the course version (read-only source; boundary file).

Why: on expert chains a model without images already answers 97 % of the pick and door questions from arm poses and time,
and drops to 64 % and 43 % on MolmoBot runs (chance 33 %): the expert always moves the same way. These runs show
MolmoBot's own door openings and picks, with the same cameras, and with the outcome from the simulator. They are the
test of every supervisor, and can be added to its training. Not part of dataset v1.

Source: the course chain, door and correction episodes and the chain / pick evaluations (`SOURCES`), all in procthor
train or official pick-demo houses, never the 100 evaluation houses. Only `open` and `pick` moments are used; driving
was scripted there. Door labels come from the course's hindsight rules (`long_horizon.dataset.labels`): door open =
succeeded; no progress for 150 steps = failed; unclear moments are dropped. Pick labels are our own (`pick_statuses`):
the course's `picked` flag needs a contact at that very instant and missed 101 of 117 held moments (December 20), so
MolmoBot's own success test decides where it was recorded, and raised objects without it are dropped. Instructions
are rewritten in our form (push or pull is never named); rooms, and objects of door-only runs, are drawn from v1
instructions.

Split by house: `calibration` = the course's development houses and 20 % of the others.

    python -m supervisor.molmobot --parts 8 --part 0      # -> prepared/supervisor_molmobot/<source>/ as supervisor.export
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re

import numpy as np

from supervisor.export import CAMERAS, HISTORY, IMAGE_SIZE, JOINTS, MAX_PREVIOUS, MAX_RECOVERIES, RAISED_M, STRIDE

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
COURSE = Path("/bigtemp/xna8aw/long-horizon-policy-learning")
EPISODES = COURSE / "datasets/long_horizon"
SOURCES = {
    "chain_teacher": EPISODES / "chain_01/episodes/teacher", "chain_offset": EPISODES / "chain_01/episodes/offset",
    "door_live": EPISODES / "long_horizon_01/episodes/live", "door_induced": EPISODES / "long_horizon_01/episodes/induced",
    "door_corrections": EPISODES / "long_horizon_01/episodes/corrections",
    "eval_chain": COURSE / "artifacts/evaluations/long_horizon_chain/eval_chain_20261201",
    "eval_pick": COURSE / "artifacts/evaluations/long_horizon_chain/pick_segment_20261202",
}
SKILL_NAMES = {"navigate": ("navigate", "approach_door"), "traverse": ("navigate", "approach_object")}
MAX_FAILED, MAX_SUCCEEDED, GAP = 3, 2, 30
PICK_YOUNG, PICK_GIVE_UP = 250, 400  # actions, as in the course's rules


def episodes(source: str) -> list[Path]:
    root = SOURCES[source]
    return sorted({p.parent.parent for depth in ("*", "*/*", "*/*/*") for p in root.glob(depth + "/inputs/queries.jsonl")})


def development_houses() -> set[str]:
    split = json.loads((EPISODES / "long_horizon_01/split.json").read_text())["pap"]
    return {str(h) for h in split["development"]}


def house_split(house: str, development: set[str]) -> str:
    number = int(re.sub(r"\D", "", house))
    return "calibration" if house in development or (number * 2654435761) % 100 < 20 else "train"


def previous_skills(names: list[str]) -> list[str]:
    return [s for name in names for s in SKILL_NAMES.get(name, (name,))]


def choose(moments: list[tuple[int, int, str]], rng) -> list[int]:
    """Indices kept of (index, action count, status) moments of one attempt: running ones `STRIDE` apart, a few of the others."""
    kept, last, count = [], {}, Counter()
    offset = rng.randrange(0, STRIDE)
    for index, step, status in moments:
        gap = STRIDE if status == "in_progress" else GAP
        limit = {"failed": MAX_FAILED, "succeeded": MAX_SUCCEEDED}.get(status)
        if status in last and step - last[status] < gap or limit is not None and count[status] >= limit:
            continue
        if status not in last and status == "in_progress" and step - moments[0][1] < offset:
            continue
        last[status] = step
        count[status] += 1
        kept.append(index)
    return kept


def pick_statuses(states: list[dict], steps: list[int]) -> list[str | None]:
    """Status of every moment of one pick attempt; None = unclear, not used. steps: actions since the attempt began."""
    judged = all("molmobot_success" in s for s in states)
    held = [bool(s["molmobot_success"] if judged else s["picked"]) for s in states]
    out = []
    for i, (s, step) in enumerate(zip(states, steps)):
        raised = (s["object_lift_m"] or 0) >= RAISED_M
        if held[i]:  # not a single blink of the test
            out.append("succeeded" if not judged or any(held[max(0, i - 1):i]) or any(held[i + 1:i + 2]) else None)
        elif raised and not judged:
            out.append(None)
        elif step < PICK_YOUNG or any(held[i:]) and not raised:
            out.append("in_progress")
        else:
            out.append("failed" if step >= PICK_GIVE_UP and not raised else None)
    return out


def export_episode(folder: Path, source: str, out_dir: Path, instructions: list[str], development: set[str]) -> list[dict]:
    import cv2
    import h5py
    from long_horizon.dataset.labels import Rules, label_episode
    if json.loads((folder / "status.json").read_text())["state"] != "complete":
        return []
    receipt = json.loads((folder / "receipt.json").read_text())
    queries = [json.loads(line) for line in (folder / "inputs/queries.jsonl").open()]
    truth = [json.loads(line) for line in (folder / "privileged/truth.jsonl").open()]
    for query in queries:  # the pick-only evaluation has one skill run and does not number it
        query["meta"].setdefault("activation", 0)
    after_open = "traverse" if queries[0]["packet"]["task"] == "nav_open_pick" else "finish"
    labels = label_episode(queries, truth, Rules(), after_open)
    house = str(receipt["house"]) if receipt.get("house") is not None else re.match(r"h(\d+)", folder.name).group(1)
    rng = random.Random(f"{source}:{folder.name}")
    sample = re.match(r"Open the door to the (.+?) and pick up the (.+)$", rng.choice(instructions))
    said = re.search(r"pick up the (.+)$", receipt.get("pick_instruction") or queries[0]["packet"]["instruction"], re.I)
    instruction = f"Open the door to the {sample[1]} and pick up the {said[1] if said else sample[2]}"
    direction = re.match(r"(push|pull)", receipt.get("door_instruction") or queries[0]["packet"]["instruction"], re.I)
    attempts, picks = {}, {}
    for i, query in enumerate(queries):
        if query["meta"]["skill"] == "pick":
            picks.setdefault(query["meta"]["activation"], []).append(i)
    state_at, pick_status = {t["action_count"]: t for t in truth}, {}  # truth can be denser than the questions
    for found in picks.values():
        pick_status.update(zip(found, pick_statuses(
            [state_at[queries[i]["meta"]["action_count"]] for i in found], [queries[i]["meta"]["skill_actions"] for i in found])))
    for i, (query, (command, _)) in enumerate(zip(queries, labels)):
        meta = query["meta"]
        if meta["skill"] == "pick":
            if pick_status[i] is not None:
                attempts.setdefault(meta["activation"], []).append((i, meta["action_count"], pick_status[i]))
            continue
        if command is None or meta["skill"] != "open":
            continue
        status = {"continue": "in_progress", "finish": "succeeded", "traverse": "succeeded"}.get(command, "failed")
        attempts.setdefault(meta["activation"], []).append((i, meta["action_count"], status))
    rows, images, joints = [], {}, {}
    for moments in attempts.values():
        status_of = {i: s for i, _, s in moments}
        for i in choose(moments, rng):
            meta, packet, status = queries[i]["meta"], queries[i]["packet"], status_of[i]
            skill, step = meta["skill"], meta["action_count"]
            if skill == "open" and direction is None:
                continue
            earlier = packet["previous_skills"]
            tried = sum(a == skill and b == "recover" for a, b in zip(earlier, earlier[1:] + [skill]))
            reason = "none" if status != "failed" else "door_not_open" if skill == "open" else "object_not_held"
            command = {"in_progress": "continue", "succeeded": "navigate" if skill == "open" else "finish"}.get(
                status, "recover" if tried < MAX_RECOVERIES else "stop")
            history = []
            for frame in packet["observation_history"]:
                at = step - frame["age_actions"]
                history.append(at)
                joints[at] = frame["joints"]
                for camera, name in frame["cameras"].items():
                    images[camera, at] = folder / "inputs" / name
            rows.append(dict(step=step, skill=skill, previous_skills=previous_skills(earlier)[-MAX_PREVIOUS:],
                             report="no_own_check", status=status, reason=reason, command=command, dataset=source,
                             file=f"{folder.name}.h5", group="molmobot", house=house, trial=0,
                             split=house_split(house, development), instruction=instruction,
                             skill_steps=meta["skill_actions"], history=history,
                             door_direction=direction[1].lower() if skill == "open" else None))
    if not rows:
        return []
    steps, wrist = sorted(joints), sorted({r["step"] for r in rows})
    temporary = out_dir / f"{folder.name}.h5.tmp"
    with h5py.File(temporary, "w") as f:
        f.attrs["source"] = str(folder)
        f.create_dataset("steps", data=np.array(steps, dtype=np.int32))
        f.create_dataset("wrist_steps", data=np.array(wrist, dtype=np.int32))
        for camera in CAMERAS:
            at = steps if camera == "head_camera" else wrist
            column = f.create_dataset(camera, (len(at),), dtype=h5py.vlen_dtype(np.uint8))
            for i, step in enumerate(at):
                picture = cv2.imread(str(images[camera, step]))
                small = cv2.resize(picture, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                column[i] = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].ravel()
        for key in JOINTS:
            f.create_dataset(f"joints/{key}", data=np.array([joints[s][key] for s in steps], dtype=np.float32))
    temporary.replace(out_dir / f"{folder.name}.h5")
    return rows


def main():
    from supervisor.rows import load_rows
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--sources", nargs="+", choices=tuple(SOURCES), default=tuple(SOURCES))
    parser.add_argument("--output", help="default prepared/supervisor_molmobot")
    parser.add_argument("--limit", type=int, help="episodes per source (check)")
    args = parser.parse_args()
    instructions = sorted({r["instruction"] for r in load_rows() if r["split"] == "train"
                           and re.match(r"Open the door to the .+? and pick up the ", r["instruction"])})
    development = development_houses()
    for source in args.sources:
        out_dir = Path(args.output or STORE / "prepared/supervisor_molmobot") / source
        out_dir.mkdir(parents=True, exist_ok=True)
        rows, errors, used = [], [], 0
        for folder in episodes(source)[args.part::args.parts][:args.limit]:
            try:
                found = export_episode(folder, source, out_dir, instructions, development)
            except Exception as error:  # count and go on; the summary says why
                errors.append(dict(episode=folder.name, error=f"{type(error).__name__}: {error}"[:300]))
                continue
            used += bool(found)
            rows += found
        (out_dir / f"rows_p{args.part:03d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary = dict(episodes=used, examples=len(rows), errors=errors,
                       counts=dict(Counter(f"{r['split']}/{r['skill']}/{r['status']}" for r in rows)))
        (out_dir / f"summary_p{args.part:03d}.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(source, json.dumps(summary)[:600], flush=True)


if __name__ == "__main__":
    main()
