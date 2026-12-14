"""NavDP training examples from recorded chains: head-depth-camera RGB-D frames, a robot-frame point goal and the
expert's future path as 24 waypoints, in NavDP's point-goal action format (memory 8 frames 5 steps = 0.5 s apart;
actions = 4 x waypoint differences, which the pretrained diffusion clips to [-1, 1]).

Waypoints are spaced by distance, not time: one every 0.2 m along the expert's recorded path (4.8 m ahead), with
the recorded yaw at that point and yaw steps limited to 0.25 rad. The expert drives fast (90th percentile
0.29 m and 0.28 rad per 0.1 s step), so the course's time spacing (one waypoint per 0.5 s) leaves the pretrained
range for almost every frame; a distance-spaced path is what NavDP outputs and the onboard follower drives at its
own speed.

Navigation segments are the chain expert's own driving, kept only when it arrived:
- navigate to the door (stage 0), ending where final align / door opening starts (stage 1, 2 or 100-199);
- pass the door, then navigate to the object (stages 8 and 4 in a row), ending where the approach (stage 5) starts;
- navigate to the object in navigate -> pick chains (stage 4), ending at the approach (stage 5).
Runs that end any other way (failure, park error, recover) are left out; after a recover, the expert's next run
counts like any other.

Query frames: every 5th frame of a segment from its start, without its last frame. Two goals per query:
- `subgoal`: the expert's position after d metres along its recorded path, d drawn per query from 0.5-2.0 m
  (onboard A* sub-goals are 1.5 m apart and NavDP drives to the next one), or the segment end if that is closer;
- `end`: the segment end (the course profile).
Each goal has its own waypoints (the path is cut at the goal; later waypoints repeat the goal). Goals are clipped
as in the course profile (x >= 0, |x|, |y| <= 10 m).

Images (`navdp.inputs.square`): RGB of every memory frame (stored once per chain; frames before the episode
start are absent and are zero images in training), depth (uint16 mm) of each query frame.

Only chains recorded after the head-depth fix (`head_depth_format`); the house split is
`pointing.export.house_split` (calibration houses = development set). Output:
$PART_BASELINE_ROOT/prepared/navdp/<dataset>/house_<id>_t<trial>.h5 + manifest_<part>.jsonl (one row per chain).

    python -m navdp.export --dataset chain_wave6_20261208 [--houses 1044] [--part p000]
"""
import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

from navdp import inputs
from pointing.export import chain_records, house_split, video_path

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
STRIDE, MEMORY, HORIZON = 5, 8, 24
SPACING_M, MAX_YAW_STEP = 0.2, 0.25
SUBGOAL_RANGE_M = (0.5, 2.0)
NAV_DOOR, FINAL_ALIGN, DOOR_OPENING, NAV_OBJECT, APPROACH, PASS_DOOR = 0, 1, 2, 4, 5, 8


def segments(phase: np.ndarray) -> list[tuple[int, int, str]]:
    """(first, last, kind) of navigation runs that end in arrival; `last` is the last navigation frame."""
    runs, start = [], 0
    for i in range(1, len(phase) + 1):
        if i == len(phase) or phase[i] != phase[start]:
            runs.append((start, i - 1, int(phase[start])))
            start = i
    out, k = [], 0
    while k < len(runs):
        first, last, p = runs[k]
        if p == NAV_DOOR:
            nxt = runs[k + 1][2] if k + 1 < len(runs) else None
            if nxt is not None and (nxt in (FINAL_ALIGN, DOOR_OPENING) or 100 <= nxt < 200):
                out.append((first, last, "door"))
            k += 1
        elif p in (PASS_DOOR, NAV_OBJECT):
            j = k
            while j + 1 < len(runs) and runs[j + 1][2] in (PASS_DOOR, NAV_OBJECT):
                j += 1
            nxt = runs[j + 1][2] if j + 1 < len(runs) else None
            if nxt == APPROACH:
                out.append((first, runs[j][1], "object_via_door" if p == PASS_DOOR else "object"))
            k = j + 1
        else:
            k += 1
    return out


def goal_frame(poses: np.ndarray, current: int, last: int, distance: float) -> int:
    """First frame after `current` that is `distance` metres along the recorded path, or `last`."""
    steps = np.linalg.norm(np.diff(poses[current:last + 1, :2], axis=0), axis=1)
    along = np.cumsum(steps)
    hit = np.flatnonzero(along >= distance)
    return current + 1 + int(hit[0]) if len(hit) else last


def path_targets(poses: np.ndarray, current: int, end: int) -> dict:
    """Robot-frame goal (the pose at `end`) and 24 waypoints every 0.2 m along the recorded path to it."""
    origin, angle = poses[current], poses[current, 2]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    path = poses[current:end + 1]
    yaw = np.unwrap(path[:, 2])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    wanted = np.minimum(SPACING_M * np.arange(1, HORIZON + 1), arc[-1])
    frame = np.minimum(np.searchsorted(arc, wanted, side="left"), len(path) - 1)
    frame[wanted >= arc[-1]] = len(path) - 1  # at the goal: the final pose, after any turn in place
    before = np.maximum(frame - 1, 0)
    span = np.where(arc[frame] > arc[before], arc[frame] - arc[before], 1.0)
    w = np.clip((wanted - arc[before]) / span, 0.0, 1.0)[:, None]
    xy = np.where(frame[:, None] == before[:, None], path[frame, :2], (1 - w) * path[before, :2] + w * path[frame, :2])
    local = np.zeros((HORIZON, 3))
    local[:, :2] = (xy - origin[:2]) @ rotation
    steps = np.clip(np.diff(np.r_[0.0, yaw[frame] - yaw[0]]), -MAX_YAW_STEP, MAX_YAW_STEP)
    local[:, 2] = np.cumsum(steps)
    actions = 4 * np.diff(np.vstack([np.zeros((1, 3)), local]), axis=0)
    if np.max(np.abs(actions)) > 1 + 1e-5:
        raise ValueError("waypoint step outside the pretrained range")
    goal = np.r_[(poses[end, :2] - origin[:2]) @ rotation, 0.0]
    goal = np.clip(goal, [0.0, -10.0, -10.0], [10.0, 10.0, 10.0])
    history = [current - STRIDE * i for i in reversed(range(MEMORY))]
    return dict(history=history, goal=goal.astype(np.float32), actions=actions.astype(np.float32),
                waypoints=local.astype(np.float32))


def read_video(path: Path, wanted: set[int], depth: bool) -> dict[int, np.ndarray]:
    import imageio.v3 as iio
    out = {}
    frames = iio.imiter(path, plugin="pyav", format="gray16le") if depth else iio.imiter(path, plugin="pyav")
    for i, frame in enumerate(frames):
        if i in wanted:
            out[i] = inputs.square(np.asarray(frame))
            if len(out) == len(wanted):
                break
    return out


def export_chain(record: dict, out_dir: Path, rng) -> dict:
    import h5py
    from navigation_opening.navdp_training.data import decode
    h5 = Path(record["h5_path"])
    with h5py.File(h5, "r") as f:
        t = f["traj_0"]
        phase = t["obs/extra/policy_phase"][:]
        poses = np.array([decode(x)["base"] for x in t["obs/agent/qpos"][:]], dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError(f"expected planar base poses, got {poses.shape}")
    found = segments(phase)
    queries, skipped = [], 0
    for seg_id, (first, last, kind) in enumerate(found):
        for current in range(first, last, STRIDE):
            distance = float(rng.uniform(*SUBGOAL_RANGE_M))
            sub = goal_frame(poses, current, last, distance)
            try:
                a = path_targets(poses, current, sub)
                b = path_targets(poses, current, last)
            except ValueError:
                skipped += 1
                continue
            queries.append(dict(segment=seg_id, kind=kind, current=current, subgoal_frame=sub, end_frame=last,
                                history=a["history"], subgoal=a["goal"], subgoal_actions=a["actions"],
                                subgoal_waypoints=a["waypoints"], end_goal=b["goal"], end_actions=b["actions"],
                                end_waypoints=b["waypoints"]))
    row = dict(house=record["house_index"], trial=record["trial"], split=house_split(record["house_index"]),
               template=record.get("chain_template"), success=bool(record.get("success")),
               retried=any(a.get("retried") for a in ((record.get("chain") or {}).get("attempts") or [])),
               segments=[dict(first=f, last=l, kind=k) for f, l, k in found], queries=len(queries),
               skipped_out_of_range=skipped)
    if not queries:
        return row
    checkpoint = re.search(r"(checkpoint_\d+)\.h5$", h5.name).group(1)
    depth_video = next(iter(sorted(h5.parent.glob(f"episode_*_head_depth_camera_depth_batch_*_{checkpoint}.mkv"))), None)
    if depth_video is None:
        raise FileNotFoundError(f"head depth video for {h5}")
    memory = sorted({i for q in queries for i in q["history"] if i >= 0})
    rgb = read_video(video_path(h5, "head_depth_camera"), set(memory), depth=False)
    depth = read_video(depth_video, {q["current"] for q in queries}, depth=True)
    missing = [i for i in memory if i not in rgb] + [q["current"] for q in queries if q["current"] not in depth]
    if missing:
        raise ValueError(f"video shorter than the h5 rows: {len(missing)} frames missing")
    name = f"house_{record['house_index']}_t{record['trial']:03d}.h5"
    path = out_dir / name
    with h5py.File(path.with_suffix(".tmp"), "w") as f:
        f.attrs["source_h5"] = str(h5)
        f.attrs["profile"] = json.dumps(dict(stride=STRIDE, memory=MEMORY, horizon=HORIZON, subgoal_range_m=SUBGOAL_RANGE_M,
                                             waypoint_spacing_m=SPACING_M, max_yaw_step=MAX_YAW_STEP,
                                             camera="head_depth_camera", image=inputs.SIZE))
        f.create_dataset("rgb_frame", data=np.array(memory, dtype=np.int32))
        f.create_dataset("rgb", data=np.stack([rgb[i] for i in memory]), compression="gzip", compression_opts=4,
                         chunks=(1, inputs.SIZE, inputs.SIZE, 3))
        f.create_dataset("depth_mm", data=np.stack([depth[q["current"]] for q in queries]).astype(np.uint16),
                         compression="gzip", compression_opts=4, chunks=(1, inputs.SIZE, inputs.SIZE))
        for key in ("segment", "current", "subgoal_frame", "end_frame"):
            f.create_dataset(key, data=np.array([q[key] for q in queries], dtype=np.int32))
        f.create_dataset("history", data=np.array([q["history"] for q in queries], dtype=np.int32))
        f.create_dataset("kind", data=np.array([q["kind"] for q in queries], dtype="S16"))
        for key in ("subgoal", "subgoal_actions", "subgoal_waypoints", "end_goal", "end_actions", "end_waypoints"):
            f.create_dataset(key, data=np.stack([q[key] for q in queries]).astype(np.float32))
    path.with_suffix(".tmp").replace(path)
    row.update(file=name, rgb_frames=len(memory))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--houses", type=int, nargs="*")
    parser.add_argument("--part", help="manifest name suffix (Slurm array task)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out_dir = STORE / "prepared" / "navdp" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.part}" if args.part else ("" if not args.houses else "_" + "_".join(map(str, args.houses)))
    manifest = out_dir / f"manifest{suffix}.jsonl"
    totals = dict(chains=0, pre_fix=0, exported=0, queries=0, skipped_out_of_range=0, failed=0)
    with manifest.open("w") as out:
        for _, record in chain_records(STORE / "datasets" / args.dataset, set(args.houses or [])):
            totals["chains"] += 1
            if not record.get("head_depth_format"):
                totals["pre_fix"] += 1
                continue
            rng = np.random.default_rng([args.seed, record["house_index"], record["trial"]])
            try:
                row = export_chain(record, out_dir, rng)
            except Exception as error:  # count and go on; the manifest row says why
                totals["failed"] += 1
                row = dict(house=record["house_index"], trial=record["trial"], error=f"{type(error).__name__}: {error}"[:300])
            totals["exported"] += int(bool(row.get("file")))
            totals["queries"] += row.get("queries", 0)
            totals["skipped_out_of_range"] += row.get("skipped_out_of_range", 0)
            out.write(json.dumps(row) + "\n")
            out.flush()
    print(json.dumps(dict(totals, manifest=str(manifest))), flush=True)


if __name__ == "__main__":
    main()
