"""A* on the setup map: the room-to-room path from the robot's estimated pose to a goal (global planner).

The path is cut into sub-goals about 1.5 m apart; NavDP drives to each sub-goal from RGB-D (local policy), so
obstacles missing from the map (moved furniture, closed doors, map errors) are its job. Obstacles are inflated
by the robot's disc radius (0.35 m, as the chain expert's A*). Same A* and path simplification as MolmoSpaces /
LRL (`molmo_spaces.utils.distance_transform_utils`), on 5 cm cells. Obstacles the robot runs into can be added
to its map (`add_obstacles`), so the next plan goes around them.

    planner = SetupMapPlanner(setup_map.load(house), level="base", seed=house)
    path = planner.plan(start_xy, goal_xy); goals = subgoals(path)

Comparison with the expert's recorded path: `python -m onboard.diagnostics plan --house 1185`.
"""
import numpy as np

from onboard import setup_map as sm

ROBOT_RADIUS_M = 0.35
SUBGOAL_SPACING_M = 1.5
MAX_SNAP_M = 1.0


DOOR_BAND_M = 0.15  # half thickness of the wall band searched for a doorway's ends
MAX_DOOR_HALF_WIDTH_M = 1.5


class SetupMapPlanner:
    def __init__(self, setup: dict, level: str = "base", seed: int = 0, robot_radius_m: float = ROBOT_RADIUS_M):
        from molmo_spaces.utils import distance_transform_utils as dtu
        self.setup, self.level, self.seed = setup, level, seed
        self.cell = setup["cell_m"]
        self.robot_radius_m = robot_radius_m
        self._dtu = dtu
        self.occupied = sm.degrade(setup["occupied"], level, seed)
        self.added_cells = 0
        self._spans = {}
        self._rebuild()

    def _rebuild(self):
        """Free space, distance fields and the A* graph from `self.occupied` (again after `add_obstacles`)."""
        import cv2
        r = int(np.ceil(self.robot_radius_m / self.cell))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        self.free = ~cv2.dilate(self.occupied.astype(np.uint8), disc).astype(bool)
        self.dt = self._dtu.make_distance_transform(self.free, self.cell)
        self.graph = self._dtu.make_grid_graph(self.free, self.dt, weight_exp=2)
        # Distance from each cell to the nearest mapped obstacle (not inflated), for the turn guard.
        self.clear = cv2.distanceTransform((~self.occupied).astype(np.uint8), cv2.DIST_L2, 5) * self.cell

    def clearance(self, xy) -> float:
        """Metres from a world point to the nearest obstacle in the robot's map (0 outside the map)."""
        r, c = sm.world_to_cell(self.setup, xy)[0]
        if not (0 <= r < self.clear.shape[0] and 0 <= c < self.clear.shape[1]):
            return 0.0
        return float(self.clear[r, c])

    def escape_direction(self, xy) -> np.ndarray | None:
        """Unit world direction in which the clearance grows fastest (away from the nearest obstacle), or None."""
        r, c = sm.world_to_cell(self.setup, xy)[0]
        h, w = self.clear.shape
        if not (2 <= r < h - 2 and 2 <= c < w - 2):
            return None
        grad_rc = np.array([self.clear[r + 2, c] - self.clear[r - 2, c], self.clear[r, c + 2] - self.clear[r, c - 2]])
        if np.linalg.norm(grad_rc) < 1e-6:
            return None
        ahead = sm.cell_to_world(self.setup, np.array([[r, c], [r + grad_rc[0], c + grad_rc[1]]], float))
        d = ahead[1] - ahead[0]
        return d / (np.linalg.norm(d) + 1e-9)

    def add_obstacles(self, xy) -> int:
        """Mark world points (N, 2) that the robot saw blocking its way as occupied and rebuild the planner.
        Returns the number of newly occupied cells."""
        rc = sm.world_to_cell(self.setup, np.asarray(xy, float).reshape(-1, 2))
        h, w = self.occupied.shape
        rc = rc[(rc[:, 0] >= 0) & (rc[:, 0] < h) & (rc[:, 1] >= 0) & (rc[:, 1] < w)]
        new = int((~self.occupied[rc[:, 0], rc[:, 1]]).sum()) if len(rc) else 0
        if new:
            self.occupied[rc[:, 0], rc[:, 1]] = True
            self.added_cells += new
            self._rebuild()
        return new

    def doorway_span(self, index: int, door: dict) -> tuple[float, float]:
        """How far the opening of a doorway reaches from its centre along the wall, (minus side, plus side) in
        metres along the tangent (-normal_y, normal_x): first mapped obstacle within ±DOOR_BAND_M of the wall line.
        Double doors in ProcTHOR are about 2 m wide, so a fixed radius around the centre misses their crossings."""
        if index in self._spans:
            return self._spans[index]
        centre = self.doorway_centre(door)
        normal = np.asarray(door.get("normal") or (1.0, 0.0), dtype=float)
        tangent = np.array([-normal[1], normal[0]])
        band = np.arange(-DOOR_BAND_M, DOOR_BAND_M + 1e-9, self.cell)
        extent = []
        for sign in (-1.0, 1.0):
            reach = MAX_DOOR_HALF_WIDTH_M
            for s in np.arange(self.cell, MAX_DOOR_HALF_WIDTH_M, self.cell):
                pts = centre + sign * s * tangent + band[:, None] * normal
                rc = sm.world_to_cell(self.setup, pts)
                inside = (rc[:, 0] >= 0) & (rc[:, 0] < self.occupied.shape[0]) & (rc[:, 1] >= 0) & \
                         (rc[:, 1] < self.occupied.shape[1])
                if not inside.all() or self.occupied[rc[:, 0], rc[:, 1]].any():
                    reach = s
                    break
            extent.append(float(reach))
        self._spans[index] = (extent[0], extent[1])
        return self._spans[index]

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

    def free_side(self, target_xy, robot_xy, distance_m: float, *, min_clearance_m: float = 0.2,
                  wanted_clearance_m: float = 0.35, max_gap_m: float = 0.3, step_deg: int = 15):
        """Where to stand `distance_m` from a target: the point around it that is free on the map and nearest to drive to,
        or None. (House 10: the cup's side facing the robot is the table itself.)"""
        best = None
        for a in np.radians(np.arange(0, 360, step_deg)):
            point = np.asarray(target_xy, float)[:2] + distance_m * np.array([np.cos(a), np.sin(a)])
            clearance = self.clearance(point)
            direct = float(np.linalg.norm(point - np.asarray(robot_xy, float)[:2]))
            if clearance < min_clearance_m or (best is not None and direct >= best[0]):
                continue
            path = self.plan(robot_xy, point)
            if path is None or np.linalg.norm(path[-1] - point) > max_gap_m:
                continue
            cost = (max(direct, float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()))
                    + 3.0 * max(0.0, wanted_clearance_m - clearance))
            if best is None or cost < best[0]:
                best = (cost, point)
        return None if best is None else best[1]

    def room_at(self, xy) -> str | None:
        r, c = sm.world_to_cell(self.setup, xy)[0]
        if not (0 <= r < self.free.shape[0] and 0 <= c < self.free.shape[1]):
            return None
        index = int(self.setup["room_grid"][r, c])
        return self.setup["room_names"][index - 1] if index else None

    def leafed_doorways(self) -> list[dict]:
        """Doorways that may hold a door leaf (their state is unknown in the setup map)."""
        return [d for d in self.setup.get("doorways", []) if d.get("has_leaf")]

    @staticmethod
    def doorway_centre(door: dict) -> np.ndarray:
        return np.asarray(door.get("centre") or door["xy"], dtype=float)

    def room_goal(self, room_name: str):
        """A free point well inside the named room (largest clearance, at least 1 m from every doorway), or None."""
        index = self.setup["room_names"].index(room_name) + 1
        mask = (self.setup["room_grid"] == index) & self.free
        if not mask.any():
            return None
        rows, cols = np.indices(mask.shape)
        world = sm.cell_to_world(self.setup, np.c_[rows.ravel(), cols.ravel()].astype(float)).reshape(*mask.shape, 2)
        away = mask.copy()
        for door in self.setup.get("doorways", []):
            away &= np.linalg.norm(world - self.doorway_centre(door), axis=-1) >= 1.0
        if away.any():
            mask = away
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
