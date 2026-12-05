"""Handle-locator data: NavDP head RGB-D at sampled base poses near a closed door, labelled from the simulator.

The robot is teleported (no physics steps) around the target door of each start case; poses where it touches
anything are skipped. Half the poses lie within 0.6 m of the recorded approach pose with any heading NavDP may
arrive with; half lie 0.7-2.6 m from the handle on the approach side, roughly facing it. Labels: handle position
in the base frame, its pixel in the 224 px frame and whether it is in view and unoccluded.

    python -m long_horizon.alignment.data --cases cases.txt --chunk 0 --per-chunk 10 --poses 40 --output D
"""
import argparse
import json
from pathlib import Path
import random
import time
import numpy as np

SIZE = 224


def sample_pose(rng, handle, approach):
    if rng.random() < .5:
        r, b = .6 * np.sqrt(rng.random()), rng.uniform(-np.pi, np.pi)
        xy = approach[:2] + r * np.array([np.cos(b), np.sin(b)])
        return np.r_[xy, approach[2] + rng.uniform(-1.6, 1.6)]
    away = approach[:2] - handle[:2]
    b = np.arctan2(away[1], away[0]) + rng.uniform(-1.2, 1.2)
    xy = handle[:2] + rng.uniform(.7, 2.6) * np.array([np.cos(b), np.sin(b)])
    to = handle[:2] - xy
    return np.r_[xy, np.arctan2(to[1], to[0]) + rng.uniform(-1., 1.)]


def project(camera, point, fov):
    """Pixel (u, v) and depth along the optical axis of a world point in the square NavDP frame."""
    forward = np.asarray(camera.forward, float) / np.linalg.norm(camera.forward)
    up = np.asarray(camera.up, float)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    d = np.asarray(point, float) - np.asarray(camera.pos, float)
    z = float(d @ forward)
    f = SIZE / 2 / np.tan(np.radians(fov) / 2)
    if z <= 1e-3:
        return np.array([np.nan, np.nan]), z
    return np.array([SIZE / 2 + f * float(d @ right) / z, SIZE / 2 - f * float(d @ up) / z]), z


def visible(pixel, z, depth, margin=.25):
    if not np.isfinite(pixel).all() or z <= .1:
        return False
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    if not (2 <= u < SIZE - 2 and 2 <= v < SIZE - 2):
        return False
    window = depth[v - 2:v + 3, u - 2:u + 3]
    window = window[window > 0]
    return bool(window.size and np.median(window) >= z - margin)


def generate(case_path, output, poses, seed):
    import mujoco
    from navigation_opening.collision_replanning import collision_contacts
    from navigation_opening.missions import load
    from navigation_opening.native import base_xyyaw, load_native_task
    from ..evaluation.navigation import NavDPDriver, TRAINING_CAMERA
    case, episode_path = load(case_path)
    sampler = None
    try:
        sampler, sim, _ = load_native_task(case, episode_path, output / "native", 2)
        driver = NavDPDriver(sim, None, case["approach_pose"], .5)
        env, view = sim.env, sim.env.robots[0].robot_view
        model, data = env.mj_model, env.mj_datas[0]
        camera = env.camera_manager.registry.cameras["navdp_head"]
        handle = np.asarray(sim.get_door_handle_position(), float)
        approach = np.asarray(case["approach_pose"], float)
        start = base_xyyaw(sim)
        rng = random.Random(f"{seed}:{case_path}")
        rows, rgbs, depths, tried = [], [], [], 0
        while len(rows) < poses and tried < poses * 8:
            tried += 1
            pose = sample_pose(rng, handle, approach)
            m = np.eye(4)
            m[:2, :2] = [[np.cos(pose[2]), -np.sin(pose[2])], [np.sin(pose[2]), np.cos(pose[2])]]
            m[:2, 3] = pose[:2]
            view.base.pose = m
            mujoco.mj_forward(model, data)
            if collision_contacts(model, data):
                continue
            rgb, depth = driver.raw()
            pixel, z = project(camera, handle, TRAINING_CAMERA["camera_fov"])
            c, s = np.cos(pose[2]), np.sin(pose[2])
            d = handle[:2] - pose[:2]
            rows.append(dict(base=pose.tolist(), handle_base=[c * d[0] + s * d[1], -s * d[0] + c * d[1], float(handle[2])],
                             pixel=pixel.tolist(), camera_depth_m=z, visible=visible(pixel, z, depth),
                             handle_distance_m=float(np.linalg.norm(d))))
            rgbs.append(rgb)
            depths.append(depth.astype(np.float16))
        np.savez_compressed(output / "frames.npz", rgb=np.stack(rgbs), depth=np.stack(depths))
        meta = dict(case=str(case_path), house=case["house_index"], instruction=case["instruction"],
                    handle_world=handle.tolist(), approach_pose=approach.tolist(), navigation_start=start.tolist(),
                    tried=tried, kept=len(rows), rows=rows)
        (output / "labels.json").write_text(json.dumps(meta) + "\n")
        return meta
    finally:
        if sampler is not None:
            sampler.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", type=Path, required=True, help="text file: one case.json path per line")
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--per-chunk", type=int, default=10)
    p.add_argument("--poses", type=int, default=40)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from navigation_opening.native import select_allocated_egl_device
    select_allocated_egl_device()
    paths = [Path(x) for x in a.cases.read_text().split()]
    for path in paths[a.chunk * a.per_chunk:(a.chunk + 1) * a.per_chunk]:
        out = a.output / path.parents[2].name
        if (out / "labels.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        began = time.perf_counter()
        try:
            meta = generate(path, out, a.poses, a.seed)
            print(json.dumps(dict(case=out.name, kept=meta["kept"], tried=meta["tried"],
                                  visible=sum(r["visible"] for r in meta["rows"]),
                                  seconds=round(time.perf_counter() - began, 1))), flush=True)
        except Exception as error:
            (out / "error.json").write_text(json.dumps(dict(type=type(error).__name__, error=str(error)[:500])) + "\n")
            print(json.dumps(dict(case=out.name, error=type(error).__name__, message=str(error)[:200])), flush=True)


if __name__ == "__main__":
    main()
