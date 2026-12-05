"""Render recorded episode states from a third-person camera that follows the robot toward the door."""
import argparse
import json
from pathlib import Path

import numpy as np


def handle_track(episode, steps):
    import h5py
    with h5py.File(episode / "steps/sensors.h5", "r") as f:
        index = f["door_state.handle_position/index_0"][:]
        values = f["door_state.handle_position/value_0"][:]
    track = np.full((steps, 3), np.nan)
    track[index[index < steps]] = values[index < steps]
    for i in range(steps):  # hold the last known position for missing rows
        if np.isnan(track[i]).any():
            track[i] = track[i - 1] if i else values[0]
    return track


def camera_path(base, handle, a):
    """Smooth look-at points; a fixed side angle relative to the robot→door direction at the end."""
    final = handle[-1, :2] - base[-1, :2]
    azimuth = np.degrees(np.arctan2(final[1], final[0])) + a.side
    target = (1 - a.door_weight) * base[:, :2] + a.door_weight * handle[:, :2]
    smooth = np.empty_like(target)
    smooth[0] = target[0]
    for i in range(1, len(target)):
        smooth[i] = smooth[i - 1] + a.follow * (target[i] - smooth[i - 1])
    gap = np.linalg.norm(base[:, :2] - handle[:, :2], axis=1)
    distance = np.clip(a.distance + .6 * gap, a.distance, a.max_distance)
    for i in range(1, len(distance)):
        distance[i] = distance[i - 1] + a.follow * (distance[i] - distance[i - 1])
    return azimuth, smooth, distance


def occluders(mujoco, model, data, eye, points, protected, visible):
    """Static scenery between the camera and any point of interest (walls, shelves)."""
    hidden, group = set(), model.geom_group.copy()
    found = np.zeros(1, np.int32)
    for point in points:
        vector = point - eye
        length = float(np.linalg.norm(vector))
        for _ in range(12):
            distance = mujoco.mj_ray(model, data, eye, vector / length, visible, 1, -1, found)
            g = int(found[0])
            if g < 0 or distance < 0 or distance > length - .05 or g in protected:
                break
            hidden.add(g)
            model.geom_group[g] = 5  # skip it for the next ray
    model.geom_group[:] = group
    return hidden


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True, help="folder with scene.mjb from export_scene")
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help=".mp4, one frame per recorded state")
    p.add_argument("--rows", default="0:-1:1", help="start:end:stride over recorded states")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--side", type=float, default=35.0, help="degrees added to the robot→door azimuth")
    p.add_argument("--elevation", type=float, default=-38.0)
    p.add_argument("--distance", type=float, default=3.2)
    p.add_argument("--max-distance", type=float, default=5.5)
    p.add_argument("--door-weight", type=float, default=.35)
    p.add_argument("--follow", type=float, default=.08)
    p.add_argument("--height-offset", type=float, default=.8)
    p.add_argument("--hide", default="ceiling", help="comma-separated name fragments of geoms to hide")
    p.add_argument("--target", required=True, help="door body name; its fixture is never hidden")
    p.add_argument("--highlight", default="0.10,0.65,0.80", help="RGB tint for the target door leaf; empty keeps it")
    p.add_argument("--window", type=int, default=12, help="keep occluders hidden this many states around a hit")
    a = p.parse_args()
    import mujoco
    model = mujoco.MjModel.from_binary_path(str(a.scene / "scene.mjb"))
    model.vis.global_.offwidth, model.vis.global_.offheight = max(a.width, 640), max(a.height, 480)
    hidden = [frag for frag in a.hide.split(",") if frag]
    count = 0
    for g in range(model.ngeom):
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        body = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "").lower()
        if any(frag in name or frag in body for frag in hidden):
            model.geom_rgba[g, 3] = 0.0
            if model.geom_matid[g] >= 0:
                model.geom_matid[g] = -1
            count += 1
    physics = np.load(a.episode / "privileged/physics.npz")
    qpos = physics["qpos"]
    truth = [json.loads(l) for l in (a.episode / "privileged/truth.jsonl").read_text().splitlines()]
    base = np.array([t["base"] for t in truth], dtype=float)[:len(qpos)]
    handle = handle_track(a.episode, len(qpos))
    azimuth, lookat, distance = camera_path(base, handle, a)
    start, end, stride = (int(x) for x in a.rows.split(":"))
    rows = list(range(len(qpos)))[start:end if end != -1 else None:stride]
    data = mujoco.MjData(model)
    body = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    roots = {model.body_rootid[body("robot_0/")], model.body_rootid[body(a.target)]}
    protected = {g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] in roots}
    visible = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    torso, base_body = body("robot_0/link_torso_5"), body("robot_0/base")
    if a.highlight:
        tint = [float(x) for x in a.highlight.split(",")] + [1.0]
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == body(a.target) and model.geom_group[g] < 3:
                model.geom_matid[g] = -1
                model.geom_rgba[g] = tint
    hits = {}
    for r in rows:
        data.qpos[:] = qpos[r]
        mujoco.mj_forward(model, data)
        az, el = np.radians(azimuth), np.radians(a.elevation)
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        center = np.array([lookat[r, 0], lookat[r, 1], a.height_offset])
        eye = center - distance[r] * forward
        points = [data.xpos[base_body] + [0, 0, .3], data.xpos[torso], handle[r], center,
                  .5 * (data.xpos[torso] + handle[r])]
        hits[r] = occluders(mujoco, model, data, eye, points, protected, visible)
    renderer = mujoco.Renderer(model, a.height, a.width)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    option = mujoco.MjvOption()
    for group in range(6):
        option.geomgroup[group] = 1 if group < 3 else 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(str(a.output), (a.width, a.height), fps=10, codec="libx264",
                                         output_params=["-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p"])
    writer.send(None)
    group = model.geom_group.copy()
    for n, r in enumerate(rows):
        data.qpos[:] = qpos[r]
        mujoco.mj_forward(model, data)
        model.geom_group[:] = group
        for k in rows:
            if abs(k - r) <= a.window:
                for g in hits[k]:
                    model.geom_group[g] = 5
        camera.lookat[:] = [lookat[r, 0], lookat[r, 1], a.height_offset]
        camera.azimuth, camera.elevation, camera.distance = azimuth, a.elevation, distance[r]
        renderer.update_scene(data, camera, option)
        writer.send(np.ascontiguousarray(renderer.render()))
    writer.close()
    (a.output.with_suffix(".json")).write_text(json.dumps(dict(rows=rows, hidden_geoms=count, azimuth=azimuth,
                                                              args={k: str(v) for k, v in vars(a).items()})) + "\n")
    print(json.dumps(dict(frames=len(rows), hidden_geoms=count, azimuth=round(float(azimuth), 1))))


if __name__ == "__main__":
    main()
