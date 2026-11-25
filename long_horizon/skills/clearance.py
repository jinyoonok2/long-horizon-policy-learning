"""Simulated clearance checks shared by the assisted skills."""
import numpy as np


def target_free(task, target):
    """Probe a base pose; touching the target door counts as free."""
    from navigation_opening.start_sampling import collision_probe
    probe, model = collision_probe(task), task.env.mj_model

    def under_target(name):
        body = model.body(name).id
        while body > 0:
            if (model.body(body).name or "") == target:
                return True
            body = int(model.body_parentid[body])
        return False

    def free(pose):
        return bool(probe(pose)) or bool(probe.last_contacts) and all(
            under_target(c["obstacle_body"]) for c in probe.last_contacts)
    return free


def motion(start, goals, *, limit=80):
    """Poses visited when rate-limited base commands chase each goal in turn."""
    from navigation_opening.native import angle_delta, relative_base_action
    pose, visited = np.asarray(start, dtype=float).copy(), []
    for goal in goals:
        goal = np.asarray(goal, dtype=float)
        for _ in range(limit):
            if np.linalg.norm(goal[:2] - pose[:2]) < 1e-3 and abs(angle_delta(goal[2], pose[2])) < 1e-3:
                break
            pose = pose + relative_base_action(pose, goal)["base"]
            visited.append(pose.copy())
    return visited


def clear(start, goals, free, *, leaving_m=.15):
    """Is the motion clear? A robot already touching something may first move off it."""
    start = np.asarray(start, dtype=float)
    touching = not free(start)
    poses = motion(start, goals)
    return all(free(p) or (touching and np.linalg.norm(p[:2] - start[:2]) < leaving_m and i + 1 < len(poses))
               for i, p in enumerate(poses))


def choose_offset(approach, offset, free, before=None):
    """First clear version of a wrong parking pose: mirrored first, then closer; None if none fits."""
    approach = np.asarray(approach, dtype=float)
    c, s = np.cos(approach[2]), np.sin(approach[2])
    forward, lateral, yaw = offset
    for scale in (1., .85, .7):
        for side, turn in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            used = (forward * scale, side * lateral * scale, turn * yaw)
            goal = approach + np.array([c * used[0] - s * used[1], s * used[0] + c * used[1], used[2]])
            around = [goal] + [goal + np.array([dx, dy, 0.]) for dx, dy in ((.03, 0), (-.03, 0), (0, .03), (0, -.03))]
            if all(free(p) for p in around) and (before is None or clear(before, [goal], free)):
                return goal, used
    return None, None
