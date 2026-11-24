"""Shared online/offline camera and proprioception contract."""
from collections import deque
import numpy as np

CAMERAS = ("head_camera", "wrist_camera_l", "wrist_camera_r")
JOINTS = ("torso", "left_arm", "right_arm", "left_gripper", "right_gripper", "head")
INPUT_PATHS = tuple("inputs/"+k for k in CAMERAS) + tuple("inputs/qpos/"+k for k in JOINTS)


def visible(observation):
    # Explicit copies prevent a provider callback from mutating controller input.
    missing = [key for key in CAMERAS if key not in observation]
    qpos = observation.get("qpos", {})
    missing += ["qpos/"+key for key in JOINTS if key not in qpos]
    if missing:
        raise ValueError("Missing planner observations: "+", ".join(missing))
    cameras, joints = {}, {}
    for key in CAMERAS:
        image = np.asarray(observation[key])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected RGB uint8 camera: "+key)
        cameras[key] = image.copy()
    for key in JOINTS:
        value = np.asarray(qpos[key], dtype=float)
        if value.ndim != 1 or not np.isfinite(value).all():
            raise ValueError("Expected finite joint vector: "+key)
        joints[key] = value.copy()
    return dict(cameras=cameras, joints=joints)


class History:
    def __init__(self, size=3):
        if type(size) is not int or size < 1:
            raise ValueError("Positive observation history size required")
        self.frames = deque(maxlen=size)

    def add(self, observation, action_count):
        self.frames.append(dict(action_count=action_count, **visible(observation)))

    def packet(self):
        return [dict(action_count=f["action_count"],
                     cameras={k:v.copy() for k,v in f["cameras"].items()},
                     joints={k:v.copy() for k,v in f["joints"].items()}) for f in self.frames]
