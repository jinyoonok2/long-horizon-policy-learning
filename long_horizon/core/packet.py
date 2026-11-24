"""The only builder of supervisor inputs, for collection, training and control.

Exact action counts and command timestamps are deliberately absent: in the v2
dataset they exposed when a boundary label was coming. Time is coarse, and all
observations sit on the live decision cadence.
"""
from collections import deque
import numpy as np

SCHEMA = "long_horizon_decision_v1"
CAMERAS = ("head_camera", "wrist_camera_l", "wrist_camera_r")
JOINTS = ("torso", "left_arm", "right_arm", "left_gripper", "right_gripper", "head")
TIME_BUCKETS = ((50, "under 5s"), (150, "5-15s"), (300, "15-30s"), (None, "over 30s"))
FIELDS = ("schema", "task", "instruction", "target_description", "current_skill",
          "time_in_skill", "previous_skills", "observation_history")
MAX_PREVIOUS = 6


def time_bucket(actions):
    if type(actions) is not int or actions < 0:
        raise ValueError("Nonnegative integer action count required")
    return next(label for limit, label in TIME_BUCKETS if limit is None or actions < limit)


def sensor_frame(observation):
    cameras, joints = {}, {}
    for name in CAMERAS:
        image = np.asarray(observation[name])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB: " + name)
        cameras[name] = image.copy()
    for name in JOINTS:
        value = np.asarray(observation["qpos"][name], dtype=float)
        if value.ndim != 1 or not np.isfinite(value).all():
            raise ValueError("Expected finite joint vector: " + name)
        joints[name] = value.copy()
    return dict(cameras=cameras, joints=joints)


class History:
    """Frames at decision cadence; older offsets are omitted until they exist."""
    def __init__(self, task):
        self.task = task
        self.frames = deque(maxlen=max(task.history_offsets) // task.cadence + 1)

    def add(self, frame, action_count):
        if action_count % self.task.cadence:
            raise ValueError("Observations must be on the decision cadence")
        if self.frames and action_count != self.frames[-1][0] + self.task.cadence:
            raise ValueError("Observation history must be contiguous")
        self.frames.append((action_count, frame))

    def selected(self):
        if not self.frames:
            raise ValueError("No observations")
        latest = self.frames[-1][0]
        by_count = dict(self.frames)
        result = []
        for offset in self.task.history_offsets:
            if latest - offset in by_count:
                frame = by_count[latest - offset]
                # Wrist views are supplied only for the current observation.
                names = CAMERAS if offset == 0 else CAMERAS[:1]
                result.append(dict(age_actions=offset, joints=frame["joints"],
                                   cameras={n: frame["cameras"][n] for n in names}))
        return result


def build(task, goal, selected_frames, current_skill, skill_actions, previous_skills):
    """Whitelist construction: no reward, success, pose, phase or simulator IDs."""
    return dict(schema=SCHEMA, task=task.name, instruction=goal.instruction,
                target_description=goal.target_description, current_skill=current_skill,
                time_in_skill=time_bucket(skill_actions),
                previous_skills=list(previous_skills)[-MAX_PREVIOUS:],
                observation_history=selected_frames)


def validate(packet, task):
    if set(packet) != set(FIELDS) or packet["schema"] != SCHEMA or packet["task"] != task.name:
        raise ValueError("Unexpected supervisor packet fields")
    names = {s.name for s in task.skills}
    if packet["current_skill"] not in names | {"idle"} or set(packet["previous_skills"]) - names:
        raise ValueError("Unknown skill in packet")
    if packet["time_in_skill"] not in {label for _, label in TIME_BUCKETS}:
        raise ValueError("Unknown time bucket")
    ages = [f["age_actions"] for f in packet["observation_history"]]
    if not ages or ages[-1] != 0 or ages != sorted(set(ages), reverse=True) or set(ages) - set(task.history_offsets):
        raise ValueError("Invalid history ages")
