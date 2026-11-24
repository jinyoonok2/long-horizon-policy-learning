"""Scripted recovery: release the handle, back away, return arms to the start posture.

Like A* navigation this is an assisted skill: it uses the robot pose and checks
simulated clearance before backing up. It holds still once finished; the
supervisor decides what follows.
"""
import numpy as np

GRIPPER_OPEN = -100.  # same clipped command the pinned opening expert uses
DIRECTIONS = (0., .5, -.5, 1., -1.)          # rad around straight back
DISTANCES = (.45, .3, .15)
STEP = .05


def choose_retreat(pose, free):
    """Longest clear straight retreat, preferring straight back; None if boxed in."""
    for distance in DISTANCES:
        for turn in DIRECTIONS:
            angle = pose[2] + np.pi + turn
            unit = np.array([np.cos(angle), np.sin(angle)])
            steps = np.arange(STEP, distance + 1e-9, STEP)
            if all(free(np.r_[pose[:2] + unit * s, pose[2]]) for s in steps):
                return np.r_[pose[:2] + unit * distance, pose[2]]
    return None


class ReleaseRetreatHome:
    def __init__(self, task, home, target, *, release_actions=10, retreat_actions=30,
                 home_actions=180, max_joint_step=.1, tolerance=.05):
        self.task, self.target = task, target
        self.home = {k: np.asarray(v, dtype=float) for k, v in home.items()}
        self.release_actions, self.retreat_actions = release_actions, retreat_actions
        self.home_actions, self.max_joint_step, self.tolerance = home_actions, max_joint_step, tolerance
        self.phase, self.count, self.goal = None, 0, None

    def _pose(self):
        from navigation_opening.native import base_xyyaw
        return base_xyyaw(self.task)

    def _clearance(self):
        from navigation_opening.start_sampling import collision_probe
        probe, model = collision_probe(self.task), self.task.env.mj_model

        def under_target(name):
            body = model.body(name).id
            while body > 0:
                if (model.body(body).name or "") == self.target:
                    return True
                body = int(model.body_parentid[body])
            return False

        def free(pose):
            # Touching the target door is expected while letting go of it.
            return probe(pose) or bool(probe.last_contacts) and all(
                under_target(c["obstacle_body"]) for c in probe.last_contacts)
        return free

    def activate(self, observation):
        self.goal = choose_retreat(self._pose(), self._clearance())
        self.phase, self.count = "release", 0

    def _advance(self, phase):
        self.phase, self.count = phase, 0

    def action(self, observation):
        from navigation_opening.native import angle_delta, relative_base_action
        if self.phase is None:
            raise RuntimeError("Recovery not activated")
        view, pose = self.task.env.robots[0].robot_view, self._pose()
        # Observation qpos is padded; the robot view holds the actual joints.
        qpos = {arm: np.asarray(view.get_move_group(arm).joint_pos) for arm in ("left_arm", "right_arm")}
        if self.phase == "release" and self.count >= self.release_actions:
            self._advance("retreat" if self.goal is not None else "home")
        if self.phase == "retreat" and (np.linalg.norm(pose[:2] - self.goal[:2]) < .03
                                        or abs(angle_delta(self.goal[2], pose[2])) > .15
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
