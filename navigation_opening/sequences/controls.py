"""Feedback controls for absolute-command replay and explicit handoff tolerances."""

from dataclasses import asdict, dataclass
import numpy as np

from ..native import angle_delta, base_xyyaw, relative_base_action


@dataclass(frozen=True)
class AlignmentLimits:
    position_m: float = .005
    heading_rad: float = .005
    joint_rad: float = .01
    gripper_m: float = .002
    base_speed_m_s: float = .01
    yaw_speed_rad_s: float = .02
    joint_speed: float = .03
    stable_frames: int = 5


def absolute_base_target(current, goal):
    """Bounded world targets; the periodic actuator adapter owns yaw continuity."""
    current, goal = np.asarray(current, dtype=float), np.asarray(goal, dtype=float)
    delta = relative_base_action(current, goal)["base"]
    target = current+delta
    normalized = angle_delta(target[2], 0.)
    target[2] = normalized
    return target


def posture_commands(task, reference):
    """Native arm/torso targets; gripper motors use explicit position feedback."""
    view = task.env.robots[0].robot_view
    command = {}
    for group in ("left_arm", "right_arm", "torso"):
        if group in task.env.robots[0].controllers:
            command[group] = np.asarray(reference[group], dtype=float)
    for group in ("left_gripper", "right_gripper"):
        move = view.get_move_group(group)
        # RB-Y1 fingers are coupled; source gripper commands are motor inputs,
        # not joint angles despite the native controller's generic mode name.
        error = float(reference[group][0])-float(move.joint_pos[0])
        command[group] = np.clip([2000.*error-20.*float(move.joint_vel[0])], -100., 100.)
    return command


def alignment(task, reference, goal, limits=AlignmentLimits()):
    view = task.env.robots[0].robot_view
    pose = base_xyyaw(task)
    errors, speeds = {}, {}
    for group, target in reference.items():
        if group == "base":
            continue
        move = view.get_move_group(group)
        errors[group] = float(np.max(np.abs(move.joint_pos-np.asarray(target))))
        speeds[group] = float(np.max(np.abs(move.joint_vel)))
    base_velocity = view.get_move_group("base").joint_vel
    metrics = dict(position_m=float(np.linalg.norm(pose[:2]-np.asarray(goal)[:2])),
        heading_rad=abs(angle_delta(goal[2], pose[2])), joint_errors=errors,
        joint_speeds=speeds, base_speed_m_s=float(np.linalg.norm(base_velocity[:2])),
        yaw_speed_rad_s=float(abs(base_velocity[2])), tolerances=asdict(limits))
    ready = (metrics["position_m"] <= limits.position_m and metrics["heading_rad"] <= limits.heading_rad
        and metrics["base_speed_m_s"] <= limits.base_speed_m_s
        and metrics["yaw_speed_rad_s"] <= limits.yaw_speed_rad_s
        and all(v <= (limits.gripper_m if "gripper" in k else limits.joint_rad) for k,v in errors.items())
        and all(v <= limits.joint_speed for v in speeds.values()))
    return bool(ready), metrics
