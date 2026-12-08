"""A* on the setup map: the room-to-room path from the robot's estimated pose to a goal (global planner).

The path is cut into sub-goals about 1.5 m apart; NavDP drives to each sub-goal from RGB-D (local policy), so
obstacles missing from the map (moved furniture, closed doors, map errors) are its job. Obstacles are inflated
by the robot's disc radius (0.35 m, as the chain expert's A*). Same A* and path simplification as MolmoSpaces /
LRL (`molmo_spaces.utils.distance_transform_utils`), on 5 cm cells.

    python -m onboard.planner check --house 1185 --trial 1 [--dataset chain_wave1_20261206]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from onboard import setup_map as sm

ROBOT_RADIUS_M = 0.35
SUBGOAL_SPACING_M = 1.5
MAX_SNAP_M = 1.0


class SetupMapPlanner:
    def __init__(self, setup: dict, level: str = "base", seed: int = 0, robot_radius_m: float = ROBOT_RADIUS_M):
        import cv2
        from molmo_spaces.utils import distance_transform_utils as dtu
        self.setup, self.level, self.seed = setup, level, seed
        self.cell = setup["cell_m"]
        self.occupied = sm.degrade(setup["occupied"], level, seed)
        r = int(np.ceil(robot_radius_m / self.cell))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        self.free = ~cv2.dilate(self.occupied.astype(np.uint8), disc).astype(bool)
        self.dt = dtu.make_distance_transform(self.free, self.cell)
        self.graph = dtu.make_grid_graph(self.free, self.dt, weight_exp=2)
        self._dtu = dtu

    def snap(self, xy):
        """Nearest free cell (row, col) within MAX_SNAP_M of a world point, or None."""
        r, c = sm.world_to_cell(self.setup, xy)[0]
        max_cells = int(MAX_SNAP_M / self.cell)
        if 0 <= r < self.free.shape[0] and 0 <= c < self.free.shape[1] and (r, c) in self.graph:
            return int(r), int(c)
        best = None
        for radius in range(1, max_cells + 1):
            for dr in range(-radius, radius + 1):
                for dc in (-radius, radius) if abs(dr) != radius else range(-radius, radius + 1):
                    cell = (int(r + dr), int(c + dc))
                    if cell in self.graph:
                        d = dr * dr + dc * dc
                        if best is None or d < best[0]:
                            best = (d, cell)
            if best is not None:
                return best[1]
        return None

    def plan(self, start_xy, goal_xy):
        """World waypoints (N, 2) of the simplified path, or None if start/goal cannot be snapped or no path."""
        import networkx as nx
        start, goal = self.snap(start_xy), self.snap(goal_xy)
        if start is None or goal is None:
            return None
        try:
            waypoints, _, _ = self._dtu.make_discrete_path(self.graph, *start, *goal, self.dt, 3, self.cell, 0.6)
        except nx.NetworkXNoPath:
            return None
        return sm.cell_to_world(self.setup, np.asarray(waypoints, float))

    def room_at(self, xy) -> str | None:
        r, c = sm.world_to_cell(self.setup, xy)[0]
        if not (0 <= r < self.free.shape[0] and 0 <= c < self.free.shape[1]):
            return None
        index = int(self.setup["room_grid"][r, c])
        return self.setup["room_names"][index - 1] if index else None

    def room_goal(self, room_name: str):
        """A free point well inside the named room (largest clearance), or None."""
        index = self.setup["room_names"].index(room_name) + 1
        mask = (self.setup["room_grid"] == index) & self.free
        if not mask.any():
            return None
        cell = np.unravel_index(np.argmax(np.where(mask, self.dt, -1)), mask.shape)
        return sm.cell_to_world(self.setup, np.asarray(cell, float))[0]


def subgoals(path: np.ndarray, spacing: float = SUBGOAL_SPACING_M) -> np.ndarray:
    """Points along the path about `spacing` apart, ending at the path's end (NavDP sub-goals)."""
    if path is None or len(path) < 2:
        return path
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    targets = np.r_[np.arange(spacing, s[-1], spacing), s[-1]]
    return np.c_[np.interp(targets, s, path[:, 0]), np.interp(targets, s, path[:, 1])]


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
    c = sub.add_parser("check")
    c.add_argument("--house", type=int, required=True)
    c.add_argument("--trial", type=int, default=1)
    c.add_argument("--dataset", default="chain_wave1_20261206")
    args = parser.parse_args()
    check(args)


if __name__ == "__main__":
    main()
