"""Sensor and issued-command history available to the v2 supervisor."""
from collections import deque
import numpy as np

CAMERAS = ("head_camera", "wrist_camera_l", "wrist_camera_r")
JOINTS = ("torso", "left_arm", "right_arm", "left_gripper", "right_gripper", "head")


def sensor_frame(observation, action_count):
    cameras, joints = {}, {}
    for name in CAMERAS:
        image = np.asarray(observation[name])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB: " + name)
        cameras[name] = image.copy()
    for name in JOINTS:
        value = np.asarray(observation["qpos"][name], dtype=float)
        if value.ndim != 1 or not np.isfinite(value).all():
            raise ValueError("Expected finite observed joint vector: " + name)
        joints[name] = value.copy()
    return dict(action_count=action_count, cameras=cameras, joints=joints)


class History:
    def __init__(self, offsets=(20, 10, 0)):
        self.offsets = tuple(offsets)
        self.frames = deque(maxlen=max(offsets) + 1)

    def add(self, observation, action_count):
        if type(action_count) is not int or action_count<0:
            raise ValueError("Nonnegative integer action count required")
        if self.frames and action_count <= self.frames[-1]["action_count"]:
            raise ValueError("Observation action indices must increase")
        self.frames.append(sensor_frame(observation, action_count))

    def packet(self):
        if not self.frames:
            raise ValueError("No observations")
        latest = self.frames[-1]["action_count"]
        selected = []
        for offset in self.offsets:
            target = max(0, latest - offset)
            matches = [f for f in self.frames if f["action_count"] <= target]
            if not matches:
                raise ValueError("Requested history is unavailable")
            f = matches[-1]
            if selected and selected[-1]["action_count"] == f["action_count"]:
                continue
            selected.append(dict(action_count=f["action_count"],
                cameras={k:v.copy() for k,v in f["cameras"].items()},
                joints={k:v.copy() for k,v in f["joints"].items()}))
        return selected


def decision_packet(goal, history, active_skill, actions, phase_actions, commands, limits):
    # Explicitly construct public information; no available-step mask, success,
    # reached-pose flag, reward, reference pose or executor.check() result.
    return dict(schema="supervisor_v2_decision", instruction=goal.instruction,
        target_description=goal.target_description, current_skill=active_skill or "idle",
        action_count=actions, skill_action_count=phase_actions,
        recent_commands=[dict(command=c["command"], action_count=c["action_count"]) for c in commands[-limits.command_history:]],
        observation_history=history.packet())
