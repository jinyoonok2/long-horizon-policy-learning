"""A* navigation. NavDP later implements the same three methods."""
import numpy as np

DIRECT_RANGE_M = 1.0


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
        elif np.linalg.norm(current[:2] - self.approach[:2]) <= DIRECT_RANGE_M:
            # Recovery backs away along a straight line, so return along one.
            self.mode = "direct"
        else:
            executor = AStarExecutor(self.task, self.target, self.approach, planner=self.cache.get("planner"))
            executor.activate(self.target)
            self.cache["planner"] = executor.planner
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
