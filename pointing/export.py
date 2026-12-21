"""Export pointing examples from recorded chains: head-depth-camera RGB frames + target text + target points.

Camera: `head_depth_camera` (the added D455-like head camera). Its RGB is pixel-aligned with head depth, so a
predicted point gives the target's 3D position directly; MolmoBot's head-camera point is that 3D point projected
with the recorded calibration. Labels: `obs/extra/object_image_points/<target>/head_depth_camera` (10 points
sampled on the visible mask, normalised x, y in [0, 1]; 0 points = not visible).

Per chain, every `--stride`-th step is a candidate; a frame becomes a positive example for a target when the
target is visible, and a negative ("not visible") example with probability `--negative-rate` otherwise.
Targets: the door handle (door chains, door stages only: navigate + open door) and the pick object (all chains).
Frames are written as JPEG (640x360) under $PART_BASELINE_ROOT/prepared/pointing/<dataset>/images/; examples
are rows of examples.jsonl with house, trial, step, stage, target, query, points, visible, split.

    python -m pointing.export --dataset chain_wave1_20261206 [--houses 1185] [--stride 10] [--part p000]
"""
import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

CAMERA = "head_depth_camera"
IMAGE_SIZE = (640, 360)
DOOR_STAGES = range(0, 200)  # policy_phase < 200: navigation to the door and door opening (200+ = pick)
OBJECT_PHRASE = re.compile(r"pick up the (.+?)(?: in the [a-z ]+)?$", re.IGNORECASE)


def object_query(instruction: str) -> str | None:
    match = OBJECT_PHRASE.search(instruction.strip().rstrip("."))
    return f"the {match.group(1)}" if match else None


def chain_records(dataset: Path, houses=None):
    folders = [dataset / f"house_{h}" for h in houses] if houses else [dataset]  # named houses: no search of the rest
    pattern = "chain_records/house_*/trial_*.json" if houses else "house_*/chain_records/house_*/trial_*.json"
    for path in sorted(p for folder in folders for p in folder.glob(pattern)):
        record = json.loads(path.read_text())
        if houses and record["house_index"] not in houses:
            continue
        if record.get("h5_saved") and record.get("h5_path"):
            yield path, record


def video_path(h5: Path, camera: str) -> Path:
    checkpoint = re.search(r"(checkpoint_\d+)\.h5$", h5.name).group(1)
    found = sorted(h5.parent.glob(f"episode_*_{camera}_batch_*_{checkpoint}.mp4"))
    if len(found) != 1:
        raise FileNotFoundError(f"{camera} video for {h5}: {found}")
    return found[0]


def read_frames(path: Path, indices: set[int]) -> dict[int, np.ndarray]:
    import imageio.v3 as iio
    out = {}
    for i, frame in enumerate(iio.imiter(path)):
        if i in indices:
            out[i] = frame
        if len(out) == len(indices):
            break
    return out


def export_chain(record: dict, out_dir: Path, stride: int, negative_rate: float, rng) -> list[dict]:
    import cv2
    import h5py
    h5 = Path(record["h5_path"])  # pre-rename records keep the old store path, a link to the current one
    with h5py.File(h5, "r") as f:
        g = f["traj_0/obs/extra/object_image_points"]
        phase = f["traj_0/obs/extra/policy_phase"][:]
        labels = {}
        for target in ("door_handle", "pickup_obj"):
            if f"{target}/{CAMERA}" in g:
                labels[target] = (g[f"{target}/{CAMERA}/num_points"][:, 0], g[f"{target}/{CAMERA}/points"][:])
    steps = len(phase)
    queries = {"pickup_obj": object_query(record.get("instruction") or "")}
    if record.get("door_body_name"):
        queries["door_handle"] = "the door handle"
    candidates = range(0, steps, stride)
    rows = []
    for step in candidates:
        for target, query in queries.items():
            if query is None or target not in labels:
                continue
            if target == "door_handle" and phase[step] not in DOOR_STAGES:
                continue
            n, pts = labels[target]
            visible = int(n[step]) > 0
            if not visible and rng.random() >= negative_rate:
                continue
            rows.append(dict(house=record["house_index"], trial=record["trial"], step=int(step),
                             stage=int(phase[step]), target=target, query=query, visible=visible,
                             points=pts[step, : int(n[step])].round(4).tolist() if visible else [],
                             template=record.get("chain_template"), success=bool(record.get("success"))))
    if not rows:
        return rows
    frames = read_frames(video_path(h5, CAMERA), {r["step"] for r in rows})
    image_dir = out_dir / "images" / f"house_{record['house_index']}"
    image_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    for row in rows:
        frame = frames.get(row["step"])
        if frame is None:  # video shorter than the h5 rows: skip, counted by the caller
            continue
        name = f"t{row['trial']:03d}_s{row['step']:05d}.jpg"
        path = image_dir / name
        if not path.exists():
            small = cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(path), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        row["image"] = str(path.relative_to(out_dir))
        kept.append(row)
    return kept


def house_split(house: int) -> str:
    """Deterministic held-out houses for model selection: 10 % of train houses by hash."""
    return "calibration" if (house * 2654435761) % 100 < 10 else "train"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--houses", type=int, nargs="*", default=None)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--negative-rate", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--part", default=None, help="manifest name suffix for one array task (default: the houses)")
    args = parser.parse_args()
    store = Path(os.environ["PART_BASELINE_ROOT"])
    dataset = store / "datasets" / args.dataset
    out_dir = store / "prepared" / "pointing" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    suffix = f"_{args.part}" if args.part else ("" if not args.houses else "_" + "_".join(map(str, args.houses)))
    manifest = out_dir / f"examples{suffix}.jsonl"
    counts = dict(chains=0, rows=0, positives=0, failed=0)
    with manifest.open("w") as out:
        for path, record in chain_records(dataset, set(args.houses or [])):
            try:
                rows = export_chain(record, out_dir, args.stride, args.negative_rate, rng)
            except Exception as exc:  # a broken chain file must not stop the export
                counts["failed"] += 1
                print("failed", path, type(exc).__name__, exc)
                continue
            counts["chains"] += 1
            for row in rows:
                row["split"] = house_split(row["house"])
                out.write(json.dumps(row) + "\n")
            counts["rows"] += len(rows)
            counts["positives"] += sum(r["visible"] for r in rows)
    print(json.dumps(dict(counts, manifest=str(manifest))))


if __name__ == "__main__":
    main()
