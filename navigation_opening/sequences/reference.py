"""Auditable feasible references; raw demonstrations and commands stay intact."""

import copy
import numpy as np


def project_fingers(reference,bounds):
    target=copy.deepcopy(reference)
    changes={}
    for group,limits in bounds.items():
        values=np.asarray(reference[group],dtype=float)
        limits=np.asarray(limits,dtype=float)
        if values.shape!=(2,) or limits.shape!=(2,2) or not np.isfinite(values).all():
            raise ValueError("Expected two coupled finger coordinates and their bounds")
        low=max(limits[0,0],-limits[1,1])
        high=min(limits[0,1],-limits[1,0])
        if low>high:
            raise ValueError("Inconsistent coupled-finger limits")
        finger=float(np.clip(values[0],low,high))
        projected=np.array([finger,-finger])
        target[group]=projected.tolist()
        if np.max(np.abs(values-projected))>1e-12:
            changes[group]=dict(original=values.tolist(),projected=projected.tolist(),
                limits=limits.tolist(),maximum_adjustment_m=float(np.max(np.abs(values-projected))))
    return target,changes


def feasible_posture(task,reference):
    view=task.env.robots[0].robot_view
    bounds={k:view.get_move_group(k).joint_pos_limits for k in ("left_gripper","right_gripper")}
    return project_fingers(reference,bounds)


def snapshot(task,reference):
    """Capture settled non-base posture; retain the original navigation goal."""
    view=task.env.robots[0].robot_view
    measured={k:view.get_move_group(k).joint_pos.copy().tolist() for k in reference}
    settled,projection=feasible_posture(task,measured)
    # Base x/y/heading are the mission goal, not a new shifted target inferred
    # from a small tracking offset in the settling controller.
    settled["base"]=copy.deepcopy(reference["base"])
    return settled,dict(measured=measured,reference=settled,projection=projection)


def episode_with_posture(episode,posture):
    result=copy.deepcopy(episode)
    for group,value in posture.items():
        if group!="base":
            result["robot"]["init_qpos"][group]=list(value)
    return result
