"""Navigation skills with one interface (activate / action / cancel): assisted A* or NavDP."""
import numpy as np
from .clearance import clear, target_free

DIRECT_RANGE_M = 1.0
ENTRY_RANGE_M = .8     # farthest clear straight move onto the planner grid
GOAL_SNAP_M = .15


def entry_path(current, path, yaw, free):
    """Prepend a checked move from an off-grid pose to the planned path."""
    gap = np.linalg.norm(path[0] - current[:2])
    if gap <= GOAL_SNAP_M:
        return path
    entry = np.r_[path[0], yaw]
    if gap <= ENTRY_RANGE_M:
        if clear(current, [entry], free):
            return path
        for distance in (.15, .3, .45, .6):
            for angle in np.arange(12) * np.pi / 6:
                via = np.r_[current[:2] + distance * np.array([np.cos(angle), np.sin(angle)]), yaw]
                if clear(current, [via, entry], free):
                    return np.vstack([via[:2], path])
    raise RuntimeError("No clear move onto the native A* grid")


class AStarNavigation:
    """First leg follows the frozen route; later legs replan from the live pose."""
    def __init__(self, task, target, approach, route=None, *, cache=None):
        self.task, self.target, self.route = task, target, route
        self.approach = np.asarray(approach, dtype=float)
        self.cache = cache if cache is not None else {}
        self.mode = self.follower = self.executor = None

    def activate(self, observation):
        from navigation_opening.heading_paths import PosePathFollower
        from navigation_opening.native import AStarExecutor, angle_delta, base_xyyaw
        current = base_xyyaw(self.task)
        poses = np.asarray((self.route or {}).get("pose_waypoints", []), dtype=float)
        if (len(poses) and np.linalg.norm(poses[0, :2] - current[:2]) <= .03
                and abs(angle_delta(poses[0, 2], current[2])) <= 1e-3):
            poses[-1] = self.approach
            self.mode, self.follower = "frozen_route", PosePathFollower(poses)
            return
        free = target_free(self.task, self.target)
        near = np.linalg.norm(current[:2] - self.approach[:2]) <= DIRECT_RANGE_M
        if near and clear(current, [self.approach], free):
            # Recovery backs away along a straight line, so return along one.
            self.mode = "direct"
            return
        try:
            self._replan(current, free)
        except (RuntimeError, ValueError):
            # Nearby with no map route: the straight line is still the best known move.
            if not near:
                raise
            self.mode = "direct_unchecked"

    def _replan(self, current, free):
        from navigation_opening.native import AStarExecutor
        executor = AStarExecutor(self.task, self.target, self.approach, planner=self.cache.get("planner"))
        self.cache["planner"] = executor.planner
        view = self.task.env.robots[0].robot_view
        path = executor.planner.motion_plan(np.r_[self.approach[:2], 0.], view)
        path = None if path is None else np.asarray(path, dtype=float)
        if path is None or path.ndim != 2 or path.shape[1] != 2 or not len(path) or not np.isfinite(path).all():
            raise RuntimeError("Native A* found no valid path")
        if np.linalg.norm(path[-1] - self.approach[:2]) > GOAL_SNAP_M:
            raise RuntimeError("Native A* snapped too far from the requested approach pose")
        # The planner starts on its free grid; first move onto it when parked off it.
        executor.path, executor.waypoint = entry_path(current, path, self.approach[2], free), 0
        self.mode, self.executor = "replanned", executor

    def action(self, observation):
        from navigation_opening.native import base_xyyaw, relative_base_action
        if self.mode is None:
            raise RuntimeError("Navigation not activated")
        if self.executor is not None:
            return self.executor.action(observation)
        current = base_xyyaw(self.task)
        if self.follower is None:
            return relative_base_action(current, self.approach)
        velocity = self.task.env.robots[0].robot_view.get_move_group("base").joint_vel
        return relative_base_action(current, self.follower.target(current, velocity))

    def cancel(self):
        self.mode = self.follower = self.executor = None


class NavDPNavigation:
    """Camera-based point-goal navigation with NavDP; no map.

    NavDP sees a head RGB-D camera matched to its training renders and the goal pose in its own frame
    (the goal comes from the task, not perception). Within `zone` metres a straight alignment completes
    the approach, exactly as in the navigation-only evaluation (`evaluation/navigation.py`).
    """
    def __init__(self, task, target, approach, model, *, zone=.5, align=True, cache=None):
        self.task, self.target, self.model, self.zone, self.align = task, target, model, zone, align
        self.approach = np.asarray(approach, dtype=float)
        self.cache = cache if cache is not None else {}
        self.driver = None

    def activate(self, observation):
        from ..evaluation.navigation import NavDPDriver
        driver = self.cache.get("driver")
        if driver is None:
            # Registers the NavDP head camera once per simulator.
            driver = self.cache["driver"] = NavDPDriver(self.task, self.model, self.approach, self.zone)
        # Every leg starts fresh toward its own goal.
        driver.approach, driver.align = self.approach, self.align
        driver.memory.clear()
        driver.target, driver.steps, driver.zone_action = None, 0, None
        driver.reset_zone()
        driver.locator = self.cache.get("locator")
        self.driver = driver

    def action(self, observation):
        if self.driver is None:
            raise RuntimeError("Navigation not activated")
        return self.driver.action(None)

    def cancel(self):
        self.driver = None
