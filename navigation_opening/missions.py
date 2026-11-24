"""Reproducible development/evaluation cases, without action demonstrations."""

import copy
import hashlib
import json
import math
import os
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
        return value.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_approach_pose(episode):
    """Use the serialized source quaternion for both planning and validation."""
    pose = episode["task"]["robot_base_pose"]
    if len(pose) != 7 or not all(math.isfinite(x) for x in pose):
        raise ValueError("Invalid source robot_base_pose")
    qw, qx, qy, qz = pose[3:]
    if abs(sum(x*x for x in (qw, qx, qy, qz))-1) > .01:
        raise ValueError("Source base quaternion is not normalized")
    if abs(qx) + abs(qy) > .001:
        raise ValueError("Development preparation expects a planar source base")
    return [pose[0], pose[1], math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))]


def prepare(source, output, start, *, seed=42, purpose="development"):
    source, output = Path(source).resolve(), Path(output)
    episode = json.loads(source.read_text())
    task = episode["task"]
    expected_split = {"development": "train", "evaluation": "val"}.get(purpose)
    if expected_split is None:
        raise ValueError("Purpose must be development or evaluation")
    if episode.get("data_split") != expected_split:
        raise ValueError("Development requires Train; evaluation requires Val episodes")
    if task.get("task_cls", "").split(".")[-1] != "DoorOpeningTask":
        raise ValueError("Expected a native DoorOpeningTask EpisodeSpec")
    if episode["robot"]["robot_name"] != "rby1m":
        raise ValueError("Expected RB-Y1 holonomic embodiment rby1m")
    if not isinstance(task.get("door_body_name"), str) or not task["door_body_name"]:
        raise ValueError("Episode must identify the target door")
    if len(start) != 3 or not all(math.isfinite(x) for x in start):
        raise ValueError("Start must contain finite world x, y, yaw")
    start = [start[0], start[1], math.atan2(math.sin(start[2]), math.cos(start[2]))]
    pose = task["robot_base_pose"]
    approach = source_approach_pose(episode)
    distance = math.hypot(start[0]-approach[0], start[1]-approach[1])
    if distance < .4:
        raise ValueError("Navigation start must be at least 0.4 m from the approach pose")
    modified = copy.deepcopy(episode)
    modified["seed"] = seed
    modified["task"]["robot_base_pose"] = [start[0], start[1], pose[2],
        math.cos(start[2]/2), 0., 0., math.sin(start[2]/2)]
    modified["robot"]["init_qpos"]["base"] = list(start)
    case = dict(schema_version=1, purpose=purpose, state="prepared_unvalidated",
                target=task["door_body_name"], instruction=episode["language"]["task_description"],
                house_index=episode["house_index"], source_split=expected_split, seed=seed,
                approach_pose=approach, navigation_start=list(start), initial_navigation_distance_m=distance,
                approach_source="native_episode_initial_base_pose_not_expert_grasp",
                source_episode=dict(path=str(source), sha256=digest(source)),
                monitor_profile="framework_state", observation_only=False,
                training_dataset_created=False, simulator_validated=False,
                upstream=json.loads((Path(__file__).parent/"configs/baseline.json").read_text()))
    output.mkdir(parents=True, exist_ok=False)
    save(output/"episode.json", modified)
    case["episode"] = dict(path="episode.json", sha256=digest(output/"episode.json"))
    save(output/"case.json", case)
    return case


def load(path):
    path = Path(path).resolve()
    case = json.loads(path.read_text())
    expected_split = {"development": "train", "evaluation": "val"}.get(case.get("purpose"))
    if case.get("schema_version") != 1 or expected_split is None:
        raise ValueError("Expected a version-1 development or evaluation case")
    if case.get("monitor_profile") != "framework_state" or case.get("observation_only") is not False:
        raise ValueError("This runner requires explicit framework-state monitor attribution")
    episode_path = (path.parent/case["episode"]["path"]).resolve()
    if episode_path.parent != path.parent or digest(episode_path) != case["episode"]["sha256"]:
        raise ValueError("Changed or nonlocal development EpisodeSpec")
    source = case["source_episode"]
    if digest(source["path"]) != source["sha256"]:
        raise ValueError("Original source EpisodeSpec changed")
    episode = json.loads(episode_path.read_text())
    if (episode["data_split"] != expected_split or case["source_split"] != expected_split
            or episode["task"]["door_body_name"] != case["target"]):
        raise ValueError("Case role or target differs from frozen EpisodeSpec")
    if episode["house_index"] != case["house_index"]:
        raise ValueError("Case house differs from frozen EpisodeSpec")
    if episode["robot"]["init_qpos"]["base"] != case["navigation_start"]:
        raise ValueError("Case navigation start differs from frozen EpisodeSpec")
    # Recheck geometry even if metadata was edited independently of EpisodeSpec.
    source_episode = json.loads(Path(source["path"]).read_text())
    if source_episode["data_split"] != expected_split:
        raise ValueError("Source episode split differs from case purpose")
    original = source_episode["task"]["robot_base_pose"]
    if case["approach_pose"] != source_approach_pose(source_episode):
        raise ValueError("Approach pose differs from native source initialization")
    start = case["navigation_start"]
    if len(start) != 3 or not all(math.isfinite(x) for x in start):
        raise ValueError("Invalid navigation start")
    if math.hypot(start[0]-original[0], start[1]-original[1]) < .4:
        raise ValueError("Navigation start is already at the approach pose")
    expected_pose = [start[0], start[1], original[2], math.cos(start[2]/2), 0., 0., math.sin(start[2]/2)]
    if episode["task"]["robot_base_pose"] != expected_pose:
        raise ValueError("Episode world placement differs from frozen navigation start")
    if case["instruction"] != episode["language"]["task_description"]:
        raise ValueError("Mission instruction differs from native episode")
    if case["seed"] != episode["seed"]:
        raise ValueError("Mission seed differs from frozen episode")
    if "navigation_plan" in case:
        plan = case["navigation_plan"]
        route_path = (path.parent/plan["path"]).resolve()
        if route_path.parent != path.parent or digest(route_path) != plan["sha256"]:
            raise ValueError("Navigation route changed or is nonlocal")
        route = json.loads(route_path.read_text())
        if (route["source_sha256"] != source["sha256"] or route["target"] != case["target"]
                or route["navigation_start"] != start or route["approach_pose"] != case["approach_pose"]
                or route["navigation_heading_mode"] not in ("align_before_translation","path_then_final_alignment")):
            raise ValueError("Navigation route differs from frozen mission")
        points = route["waypoints"]
        if len(points) < 2 or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in points):
            raise ValueError("Invalid frozen navigation route")
        if math.dist(points[0], start[:2]) > .03 or math.dist(points[-1], case["approach_pose"][:2]) > .001:
            raise ValueError("Navigation route endpoints differ from frozen mission")
        length = sum(math.dist(a,b) for a,b in zip(points[:-1], points[1:]))
        if (abs(length-route["path_length_m"]) > 1e-6
                or not route["limits"]["minimum_path_m"] <= length <= route["limits"]["maximum_path_m"]):
            raise ValueError("Navigation route distance differs from frozen constraints")
        if route["navigation_heading_mode"]=="path_then_final_alignment":
            import numpy as np
            from .heading_paths import pose_waypoints
            expected=pose_waypoints(points,start[2],case["approach_pose"][2])
            actual=np.asarray(route.get("pose_waypoints",[]),dtype=float)
            if actual.shape!=expected.shape or not np.allclose(actual,expected,rtol=0.,atol=1e-8):
                raise ValueError("Frozen pose route differs from translation path and final opening heading")
    return case, episode_path
