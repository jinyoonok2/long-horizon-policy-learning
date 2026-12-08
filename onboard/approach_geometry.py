"""Standing poses at the chain hand-overs, measured from recorded successful chains (boundary file: training labels).

The approach skill must leave the robot where our expert chains hand over to the door and pick experts, i.e. where
the manipulation data starts (decision 9). Measured per successful chain:

- Door: base pose at the hand-over (first door-expert step, policy_phase 100-199; the door expert then moves the
  base itself, as MolmoBot does), relative to the handle of the closed door: horizontal distance r, angle a between
  (base - handle) and the door normal on the robot's side (0 = straight in front), and facing error f (heading vs
  direction to the handle). No hinge side is needed, so the robot can apply the rule from what it sees. Split by
  push/pull.
- Pick: base pose at the first pick-expert step (policy_phase >= 200): horizontal distance base -> object centre and
  facing error (angle from the robot's heading to the object, absolute).

Handle, hinge and object positions come from the house scene (scenes load with doors open: every joint of the
door is set to 0 = closed first; objects at their scene pose).

    python -m onboard.approach_geometry measure [--limit 300]   # -> prepared/approach/geometry.json
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

from onboard.sensors import xyyaw
from onboard.setup_map import scene_dir

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
OUT = STORE / "prepared/approach/geometry.json"
DOOR_TEMPLATE = "navigate>open_door>navigate>pick"


def successful_chains(limit: int):
    rows = []
    for path in sorted(glob.glob(str(STORE / "datasets/chain_*/house_*/chain_records/house_*/trial_*.json"))):
        r = json.loads(Path(path).read_text())
        if r.get("success") and r.get("h5_path") and Path(r["h5_path"]).exists():
            rows.append(r)
    # one chain per (house, trial, template): ablation datasets repeat houses
    seen, unique = set(), []
    for r in rows:
        key = (r["house_index"], r["trial"], r.get("chain_template") or DOOR_TEMPLATE, r["instruction"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return sorted(unique, key=lambda r: (r["house_index"], r["trial"]))[:limit]


def handover(h5_path: str):
    import h5py
    with h5py.File(h5_path, "r") as f:
        phase = f["traj_0/obs/extra/policy_phase"][:]
        poses = f["traj_0/obs/extra/robot_base_pose"][:]
    door = np.flatnonzero((phase >= 100) & (phase < 200))
    pick = np.flatnonzero(phase >= 200)
    return (xyyaw(poses[door[0]]) if len(door) else None), (xyyaw(poses[pick[0]]) if len(pick) else None)


_SCENE = {}


def scene_points(house: int, door_name: str | None, object_name: str):
    import mujoco
    from molmo_spaces.env.data_views import Door
    if house not in _SCENE:
        _SCENE.clear()  # rows are sorted by house: keep one scene in memory
        model = mujoco.MjModel.from_xml_path(str(scene_dir("train") / f"train_{house}.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        _SCENE[house] = data
    data = _SCENE[house]
    handle = hinge = None
    if door_name:
        door = Door(door_name, data)
        for j in door.joint_ids:
            data.qpos[door.joint_id2qpos_adr[j]] = 0.0
        mujoco.mj_forward(data.model, data)
        handle = np.asarray(door.get_handle_pose()[:3], dtype=float)
        hinge = np.asarray(data.xanchor[door.joint_ids[door.get_hinge_joint_index()]], dtype=float)
    return handle, hinge, np.asarray(data.body(object_name).xpos, dtype=float)


def door_offsets(base, handle, hinge):
    wall = hinge[:2] - handle[:2]
    wall = wall / np.linalg.norm(wall)
    n = np.array([-wall[1], wall[0]])
    rel = base[:2] - handle[:2]
    if rel @ n < 0:
        n = -n
    r = float(np.hypot(*rel))
    angle = float(math.atan2(abs(rel @ wall), rel @ n))
    to_handle = math.atan2(-rel[1], -rel[0]) - base[2]
    return r, angle, float(abs(math.atan2(math.sin(to_handle), math.cos(to_handle))))


def pick_offsets(base, obj):
    d = obj[:2] - base[:2]
    error = math.atan2(d[1], d[0]) - base[2]
    return float(np.hypot(*d)), float(abs(math.atan2(math.sin(error), math.cos(error))))


def summary(values):
    a = np.asarray(values, dtype=float)
    q = np.percentile(a, [10, 25, 50, 75, 90])
    return dict(n=len(a), p10=q[0], p25=q[1], median=q[2], p75=q[3], p90=q[4])


def measure(args):
    rows = successful_chains(args.limit)
    door = {True: [], False: []}
    pick, raw_rows = [], []
    for i, r in enumerate(rows):
        template = r.get("chain_template") or DOOR_TEMPLATE
        door_name = r["door_body_name"] if template == DOOR_TEMPLATE else None
        try:
            base_door, base_pick = handover(r["h5_path"])
            handle, hinge, obj = scene_points(r["house_index"], door_name, r["pickup_obj_name"])
        except Exception as error:
            print("skip", r["house_index"], r["trial"], repr(error)[:120], flush=True)
            continue
        if door_name and base_door is not None:
            door[bool(r["door_push"])].append(door_offsets(base_door, handle, hinge))
            raw_rows.append(dict(kind="door", house=r["house_index"], trial=r["trial"], push=bool(r["door_push"]),
                                 values=door[bool(r["door_push"])][-1]))
        if base_pick is not None:
            pick.append(pick_offsets(base_pick, obj))
            raw_rows.append(dict(kind="pick", house=r["house_index"], trial=r["trial"], values=pick[-1]))
        if i % 20 == 0:
            print(f"{i + 1}/{len(rows)} chains", flush=True)
    result = dict(source="successful chains in baseline/datasets/chain_*; onboard/approach_geometry.py",
                  chains=len(rows))
    for push, values in door.items():
        v = np.asarray(values)
        stats = dict(distance=summary(v[:, 0]), normal_angle=summary(v[:, 1]), facing_error=summary(v[:, 2]))
        rule = dict(distance_m=stats["distance"]["median"], normal_angle_rad=stats["normal_angle"]["median"],
                    tolerance_m=max(0.05, (stats["distance"]["p75"] - stats["distance"]["p25"]) / 2),
                    yaw_tolerance_rad=max(0.1, stats["facing_error"]["p75"]))
        result["door_push" if push else "door_pull"] = dict(stats=stats, rule=rule)
    v = np.asarray(pick)
    stats = dict(distance=summary(v[:, 0]), facing_error=summary(v[:, 1]))
    result["pick"] = dict(stats=stats, rule=dict(
        distance_m=stats["distance"]["median"],
        tolerance_m=max(0.05, (stats["distance"]["p75"] - stats["distance"]["p25"]) / 2),
        yaw_tolerance_rad=max(0.1, stats["facing_error"]["p75"])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    OUT.with_name("handovers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw_rows))
    print(json.dumps({k: (v["rule"] if isinstance(v, dict) and "rule" in v else v) for k, v in result.items()},
                     indent=1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()
    measure(args)


if __name__ == "__main__":
    main()
