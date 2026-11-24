"""Scripted recovery: release the handle, back away, return arms to the start posture.

Uses proprioception and its own timing only. It holds still once finished; the
supervisor decides what follows.
"""
import numpy as np

GRIPPER_OPEN = -100.  # same clipped command the pinned opening expert uses


class ReleaseRetreatHome:
    def __init__(self, task, home, *, release_actions=10, retreat_m=.45, retreat_actions=30,
                 home_actions=90, max_joint_step=.06, tolerance=.05):
        self.task, self.home = task, {k: np.asarray(v, dtype=float) for k, v in home.items()}
        self.release_actions, self.retreat_m = release_actions, retreat_m
        self.retreat_actions, self.home_actions = retreat_actions, home_actions
        self.max_joint_step, self.tolerance = max_joint_step, tolerance
        self.phase, self.count, self.goal = None, 0, None

    def _pose(self):
        from navigation_opening.native import base_xyyaw
        return base_xyyaw(self.task)

    def activate(self, observation):
        pose = self._pose()
        back = -np.array([np.cos(pose[2]), np.sin(pose[2])]) * self.retreat_m
        self.goal = np.r_[pose[:2] + back, pose[2]]
        self.phase, self.count = "release", 0

    def _advance(self, phase):
        self.phase, self.count = phase, 0

    def action(self, observation):
        from navigation_opening.native import relative_base_action
        if self.phase is None:
            raise RuntimeError("Recovery not activated")
        view, pose = self.task.env.robots[0].robot_view, self._pose()
        # Observation qpos is padded; the robot view holds the actual joints.
        qpos = {arm: np.asarray(view.get_move_group(arm).joint_pos) for arm in ("left_arm", "right_arm")}
        if self.phase == "release" and self.count >= self.release_actions:
            self._advance("retreat")
        if self.phase == "retreat" and (np.linalg.norm(pose[:2] - self.goal[:2]) < .03
                                        or self.count >= self.retreat_actions):
            self._advance("home")
        if self.phase == "home":
            error = max(np.abs(self.home[a] - qpos[a]).max() for a in ("left_arm", "right_arm"))
            if error < self.tolerance or self.count >= self.home_actions:
                self._advance("hold")
        self.count += 1
        command = dict(left_gripper=np.array([GRIPPER_OPEN]), right_gripper=np.array([GRIPPER_OPEN]),
                       base=np.zeros(3))
        if self.phase == "retreat":
            command["base"] = relative_base_action(pose, self.goal)["base"]
        elif self.phase == "home":
            for arm in ("left_arm", "right_arm"):
                command[arm] = np.clip(self.home[arm] - qpos[arm], -self.max_joint_step, self.max_joint_step)
            # Height-mode torso takes one scalar, stored as the second torso joint.
            command["torso"] = np.array([self.home["torso"][1]])
        return command

    def cancel(self):
        self.phase = None
