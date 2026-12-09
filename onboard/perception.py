"""Geometry from the robot's own sensors: head depth -> points, obstacle checks, image projection (no learning).

Frames: camera calibration is `base_from_camera_cv` (OpenCV camera: x right, y down, looks along +z) and `K`
(OpenCV intrinsics for the real image size). The base frame is the robot's (x forward, y left, z up). Map coordinates come from the pose
estimate, so every map point inherits the localization error, as on a real robot.
"""
import math

import numpy as np

DEPTH_CAMERA = "head_depth_camera"
POINT_CAMERA = "head_camera"  # MolmoBot's point-prompt camera
ROBOT_HALF_WIDTH_M = 0.35
FLOOR_M, CEILING_M = 0.05, 1.6
# The robot's own arms at home, seen by the head depth camera (house 1185 start: gripper points 0.24-0.40 m ahead,
# 1.22-1.37 m high). Navigate and approach bring the arms home first, so this box is the robot itself.
SELF_X_M, SELF_Y_M, SELF_Z_M = 0.5, 0.5, 1.0


def to_map(points_base: np.ndarray, pose) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(points_base, dtype=float).reshape(-1, points_base.shape[-1])
    out = p.copy()
    out[:, 0] = x + c * p[:, 0] - s * p[:, 1]
    out[:, 1] = y + s * p[:, 0] + c * p[:, 1]
    return out.reshape(points_base.shape)


def to_base(points_map: np.ndarray, pose) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(points_map, dtype=float).copy()
    dx, dy = p[..., 0] - x, p[..., 1] - y
    p[..., 0], p[..., 1] = c * dx + s * dy, -s * dx + c * dy
    return p


def unproject(obs, pixels=None, stride: int = 4) -> np.ndarray:
    """Head depth -> 3D points in the base frame. `pixels` (N, 2) as (u, v) gives those points (NaN where the
    depth has no return); otherwise every `stride`-th pixel with a return."""
    depth = obs[DEPTH_CAMERA + "_depth"]
    cal = obs["calibration"][DEPTH_CAMERA]
    K, base_from_cam = cal["K"], cal["base_from_camera_cv"]
    if pixels is None:
        v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        u, v = u.ravel(), v.ravel()
    else:
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        u = np.clip(np.round(pixels[:, 0]).astype(int), 0, depth.shape[1] - 1)
        v = np.clip(np.round(pixels[:, 1]).astype(int), 0, depth.shape[0] - 1)
    d = depth[v, u].astype(float)
    if pixels is None:
        keep = d > 0
        u, v, d = u[keep], v[keep], d[keep]
    else:
        d = np.where(d > 0, d, np.nan)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    cam = np.stack([x, y, d, np.ones_like(d)], axis=-1)
    return (cam @ base_from_cam.T)[:, :3]


def project(obs, points_base: np.ndarray, camera: str = POINT_CAMERA) -> tuple[np.ndarray, np.ndarray]:
    """Base-frame points -> normalized image coordinates (x, y in 0-1) of `camera`, and an in-view mask."""
    cal = obs["calibration"][camera]
    K, base_from_cam = cal["K"], cal["base_from_camera_cv"]
    image = obs[camera]
    p = np.c_[np.asarray(points_base, dtype=float).reshape(-1, 3), np.ones(len(np.atleast_2d(points_base)))]
    cam = np.linalg.solve(base_from_cam, p.T).T
    depth = cam[:, 2]
    u = K[0, 0] * cam[:, 0] / np.where(depth > 0, depth, np.nan) + K[0, 2]
    v = K[1, 1] * cam[:, 1] / np.where(depth > 0, depth, np.nan) + K[1, 2]
    h, w = image.shape[:2]
    xy = np.c_[u / w, v / h]
    inside = (depth > 0) & (xy[:, 0] >= 0) & (xy[:, 0] <= 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= 1)
    return xy, inside


def obstacle_points(obs, distance_m: float = 0.5, half_width_m: float = ROBOT_HALF_WIDTH_M,
                    direction=(1.0, 0.0)) -> np.ndarray:
    """Head-depth points (base frame, N x 3) between floor and head height in the corridor the base would sweep
    within `distance_m` along `direction` (base frame). Only the head camera's field of view is covered."""
    points = unproject(obs)
    d = np.asarray(direction, dtype=float)
    d = d / (np.linalg.norm(d) + 1e-9)
    along = points[:, :2] @ d
    across = points[:, :2] @ np.array([-d[1], d[0]])
    own = (points[:, 0] < SELF_X_M) & (np.abs(points[:, 1]) < SELF_Y_M) & (points[:, 2] > SELF_Z_M)
    hit = ((along > 0.1) & (along < 0.1 + distance_m) & (np.abs(across) < half_width_m)
           & (points[:, 2] > FLOOR_M) & (points[:, 2] < CEILING_M) & ~own)
    return points[hit]


def obstacle_ahead(obs, distance_m: float = 0.5, half_width_m: float = ROBOT_HALF_WIDTH_M,
                   direction=(1.0, 0.0), min_points: int = 30) -> bool:
    """True if `obstacle_points` finds at least `min_points` in the swept corridor."""
    return len(obstacle_points(obs, distance_m, half_width_m, direction)) >= min_points


def passage_free(obs, point_map, pose, half_width_m: float = 0.3, min_points: int = 30) -> bool | None:
    """Is the straight corridor from the robot to `point_map` (e.g. a doorway centre) free in head depth?
    None if the doorway is outside the depth camera's view (no evidence either way)."""
    target = to_base(np.asarray(point_map, dtype=float)[None, :2], pose)[0]
    distance = float(np.hypot(*target))
    xy, inside = project(obs, np.array([[target[0], target[1], 0.5]]), camera=DEPTH_CAMERA)
    if not inside[0]:
        return None
    return not obstacle_ahead(obs, distance_m=distance + 0.3, half_width_m=half_width_m, direction=target,
                              min_points=min_points)
