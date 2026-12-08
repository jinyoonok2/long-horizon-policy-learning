"""Checks of onboard components against simulator truth (boundary file: reads recorded truth on purpose).

    python -m onboard.diagnostics plan --house 1185 --trial 1 [--dataset chain_wave1_20261206]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from onboard import setup_map as sm
from onboard.planner import SetupMapPlanner, subgoals


def check(args):
    """Plan from a recorded chain's start to its pick approach pose at none / base / 2x; compare with the expert."""
    import h5py
    store = Path(os.environ["PART_BASELINE_ROOT"])
    folder = store / "datasets" / args.dataset / f"house_{args.house}" / "chain_records" / f"house_{args.house}"
    record = json.loads((folder / f"trial_{args.trial:03d}.json").read_text())
    if not sm.store_path(args.house).exists():
        sm.save(sm.build(args.house))
    setup = sm.load(args.house)
    start, goal = np.asarray(record["robot_base_pose"])[:2], np.asarray(record["pick_approach_pose"])[:2]
    expert = None
    if record.get("h5_path"):
        h5 = Path(record["h5_path"])  # old store path: a compatibility link to the current store
        if h5.exists():
            with h5py.File(h5, "r") as f:
                expert = f["traj_0/obs/extra/robot_base_pose"][:, :2]
    marks = [(np.asarray([start]), (0, 160, 0)), (np.asarray([goal]), (160, 0, 160))]
    if expert is not None:
        marks.append((expert, (255, 160, 0)))
    for level in sm.LEVELS:
        planner = SetupMapPlanner(setup, level, seed=args.house)
        path = planner.plan(start, goal)
        length = None if path is None else float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        rooms = None if path is None else [planner.room_at(p) for p in subgoals(path)]
        print(f"{level}: start room {planner.room_at(start)}, goal room {planner.room_at(goal)}, "
              f"path {'none' if path is None else f'{len(path)} waypoints, {length:.2f} m'}, sub-goal rooms {rooms}")
        if path is not None:
            dense = np.concatenate([np.linspace(a, b, 20) for a, b in zip(path[:-1], path[1:])])
            out = sm.store_path(args.house).with_name(f"house_{args.house}_plan_{level}.png")
            sm.png(setup, out, planner.occupied, marks + [(dense, (0, 0, 255))])
    if expert is not None:
        print(f"expert base path {np.linalg.norm(np.diff(expert, axis=0), axis=1).sum():.2f} m over {len(expert)} steps "
              f"(red = A*, light blue = expert, green = start, purple = pick approach; cv2 colours are BGR)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("plan")
    c.add_argument("--house", type=int, required=True)
    c.add_argument("--trial", type=int, default=1)
    c.add_argument("--dataset", default="chain_wave1_20261206")
    args = parser.parse_args()
    check(args)


if __name__ == "__main__":
    main()
