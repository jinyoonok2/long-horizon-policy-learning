"""Import LRL and PAP success270 demonstrations onto the live decision cadence.

Grids are anchored so the handoff and completion frames are ordinary queries:
no example can be recognised as a switch from its timing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import random
import h5py
import numpy as np
from PIL import Image
from ..core.contracts import CONTINUE, FINISH
from ..core.packet import CAMERAS, JOINTS, SCHEMA, build, validate
from ..core.contracts import Goal
from ..tasks.nav_open_door import TASK

SIDE, QUALITY = 448, 90
GOAL_TEXT = "the door named in the instruction"


def specs(opening, success, total, *, post_success, ambiguous=10, cadence=5):
    """Frame-level queries: dict(frame, skill, skill_actions, command, start)."""
    if not 0 < opening < success < total:
        raise ValueError("Invalid demonstration boundaries")
    start = opening % cadence
    rows = [dict(frame=start, skill="idle", skill_actions=0, command="navigate", start=start)]
    for frame in range(start + cadence, opening + 1, cadence):
        if frame == opening:
            command = "open"
        elif opening - frame <= ambiguous:
            continue  # nearly arrived: visually ambiguous, so unlabelled
        else:
            command = CONTINUE
        rows.append(dict(frame=frame, skill="navigate", skill_actions=frame - start, command=command, start=start))
    # Without frames after success, shift the opening grid to land on it.
    anchor = opening if post_success else opening + (success - opening) % cadence
    last = success + post_success
    for frame in range(anchor + cadence, min(last, total - 1) + 1, cadence):
        rows.append(dict(frame=frame, skill="open", skill_actions=frame - anchor,
                         command=FINISH if frame >= success else CONTINUE, start=start))
    return rows


def live_instruction(text):
    """Match the wording live episodes use, so phrasing cannot identify a source."""
    verbs = [v for v in ("push", "pull") if v in text.lower()]
    if len(verbs) != 1:
        raise ValueError("Unrecognised instruction: " + text)
    return verbs[0].capitalize() + " the door open"


def subsample(rows, keep, rng):
    """Keep every switch, the hard negatives beside it, and random other frames."""
    switches = [r for r in rows if r["command"] != CONTINUE]
    frames = [r["frame"] for r in switches]
    negatives = [r for r in rows if r["command"] == CONTINUE]
    hard = [r for r in negatives if any(0 < f - r["frame"] <= 30 for f in frames)]
    others = [r for r in negatives if r not in hard]
    rng.shuffle(others)
    return sorted(switches + hard + others[:max(0, keep - len(hard))], key=lambda r: r["frame"])


def wanted(rows):
    head, full = set(), set()
    for r in rows:
        full.add(r["frame"])
        head |= {r["frame"] - o for o in TASK.history_offsets if r["frame"] - o >= r["start"]}
    return head, full


def save_image(path, pixels):
    image = Image.fromarray(pixels).convert("RGB")
    image.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=QUALITY, subsampling=0)


def decode_text(value):
    if isinstance(value, np.ndarray):
        value = value.tobytes()
    if isinstance(value, bytes):
        value = value.decode().rstrip("\0")
    return json.loads(value)


def save_video_frames(paths, head, full, folder):
    import cv2
    for camera in CAMERAS:
        need = head if camera == "head_camera" else full
        capture = cv2.VideoCapture(str(paths[camera]))
        for i in range(max(need) + 1):
            if not capture.grab():
                raise ValueError("Video shorter than required")
            if i in need:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError("Video decode failed")
                save_image(folder / f"{i:06d}_{camera}.jpg", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        capture.release()


def load_lrl(case, head, full, folder):
    with h5py.File(case["source_h5"]["path"], "r") as f:
        qpos = f["traj_0/obs/agent/qpos"]
        joints = {i: {k: decode_text(qpos[i])[k] for k in JOINTS} for i in head}
        success = f["traj_0/success"][:].astype(bool)
    save_video_frames({c: case["source_videos"][c]["path"] for c in CAMERAS}, head, full, folder)
    return joints, success


def load_pap(path, head, full, folder):
    joints = {}
    with h5py.File(path, "r") as f:
        for i in sorted(head):
            node = f[f"observations/{i:06d}/inputs"]
            joints[i] = {k: np.asarray(node["qpos"][k][()], dtype=float).reshape(-1).tolist() for k in JOINTS}
            for camera in (CAMERAS if i in full else CAMERAS[:1]):
                with Image.open(io.BytesIO(node[camera][()].tobytes())) as image:
                    save_image(folder / f"{i:06d}_{camera}.jpg", np.asarray(image.convert("RGB")))
    return joints, None


def import_case(job, root, keep, seed):
    root = Path(root)
    rng = random.Random(f"{seed}:{job['source']}:{job['case_id']}")
    rows = subsample(specs(job["opening"], job["success"], job["total"], post_success=job["post_success"]), keep, rng)
    head, full = wanted(rows)
    relative = Path("demos") / job["source"] / job["case_id"]
    if (root / relative).exists():
        raise FileExistsError(root / relative)
    joints, success = (load_lrl(job["case"], head, full, root / relative) if job["source"] == "lrl601"
                       else load_pap(job["path"], head, full, root / relative))
    result = []
    for r in rows:
        if r["command"] == FINISH and success is not None and not success[r["frame"]]:
            continue
        frames = []
        for offset in TASK.history_offsets:
            i = r["frame"] - offset
            if i >= r["start"]:
                names = CAMERAS if offset == 0 else CAMERAS[:1]
                frames.append(dict(age_actions=offset, joints=joints[i],
                                   cameras={n: str(relative / f"{i:06d}_{n}.jpg") for n in names}))
        packet = build(TASK, Goal(live_instruction(job["instruction"]), GOAL_TEXT), frames, r["skill"], r["skill_actions"],
                       ["navigate"] if r["skill"] == "open" else [])
        validate(packet, TASK)
        result.append(dict(task=TASK.name, partition=job["partition"], house=f"{job['source']}:{job['house']}",
                           episode=job["case_id"], origin="demo_" + job["source"], query=r["frame"],
                           target=dict(command=r["command"]), label_reason="recorded_teacher", inputs=packet))
    return result


def jobs(root):
    root = Path(root)
    split = json.loads((root / "split.json").read_text())
    result = []
    for c in json.loads((root / "sources/lrl601/source_manifest.json").read_text())["cases"]:
        if c["eligible"] and c["partition"] == "train":
            result.append(dict(source="lrl601", case_id=c["case_id"], house=c["house"], partition="train", case=c,
                               instruction=c["instruction"], opening=c["opening"], success=c["first_success"],
                               total=c["frames"], post_success=20))
    prepared = json.loads((root / "dataset.json").read_text())["pap_decisions"]
    houses = {h: p for p in ("train", "calibration") for h in split["pap"][p]}
    boundary = {}
    for line in (Path(prepared) / "train.jsonl").open():
        r = json.loads(line)
        e = boundary.setdefault(r["case_id"], dict(house=r["house"], instruction=r["inputs"]["instruction"]))
        if r["target"]["command"] in ("open", "finish"):
            e[r["target"]["command"]] = r["observation"]
    for case_id, e in sorted(boundary.items()):
        if e["house"] in houses and "open" in e and "finish" in e:
            result.append(dict(source="pap_success270", case_id=case_id, house=e["house"], partition=houses[e["house"]],
                               path=str(root / "sources/pap_success270/episodes" / case_id / "mission/trajectory.h5"),
                               instruction=e["instruction"], opening=e["open"], success=e["finish"],
                               total=e["finish"] + 1, post_success=0))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keep", type=int, default=14, help="continue examples per episode")
    p.add_argument("--limit", type=int)
    p.add_argument("--only", choices=("lrl601", "pap_success270"))
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    output = a.output or a.root / "demos/rows.jsonl"
    if output.exists():
        raise FileExistsError(output)
    selected = [j for j in jobs(a.root) if a.only in (None, j["source"])]
    if a.limit:
        selected = selected[:a.limit]
    rows, errors = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(import_case, j, str(a.root), a.keep, 20261124): j for j in selected}
        for number, f in enumerate(as_completed(futures), 1):
            try:
                rows += f.result()
            except Exception as error:
                errors.append(dict(case_id=futures[f]["case_id"], error=f"{type(error).__name__}: {error}"))
            if number % 50 == 0:
                print(number, len(selected), len(errors), flush=True)
    rows.sort(key=lambda r: (r["origin"], r["episode"], r["query"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    output.write_text(text)
    counts = {}
    for r in rows:
        key = r["origin"] + "/" + r["partition"]
        counts.setdefault(key, {}).setdefault(r["target"]["command"], 0)
        counts[key][r["target"]["command"]] += 1
    summary = dict(episodes=len(selected), rows=len(rows), counts=counts, errors=errors,
                   rows_sha256=hashlib.sha256(text.encode()).hexdigest())
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
