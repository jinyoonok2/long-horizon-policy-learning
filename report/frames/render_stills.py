"""Third-person still frames of a recorded evaluation episode, replayed from its saved simulator states.

Nothing is drawn or generated: each image is a MuJoCo render of the episode's recorded qpos (privileged/physics.npz)
in the scene exported by tools/demo_video/export_scene.py. Only the camera is chosen here; the ceiling and walls
between the camera and the robot are hidden (as in tools/demo_video/render_states.py).

    python render_stills.py --scene DIR --episode RUN --shots shots.json --output DIR
shots.json: [{"name": "...", "row": 470, "focus": "robot"|"door"|"object", "az_from": "yaw"|"focus", "side": 35,
              "elevation": -35, "distance": 3.0, "weight": 0.5}, ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--shots", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    a = p.parse_args()
    import imageio.v2 as imageio
    import mujoco
    from tools.demo_video.render_states import handle_track, occluders
    model = mujoco.MjModel.from_binary_path(str(a.scene / "scene.mjb"))
    model.vis.global_.offwidth, model.vis.global_.offheight = a.width, a.height
    for g in range(model.ngeom):
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        body = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "").lower()
        if "ceiling" in name or "ceiling" in body:
            model.geom_rgba[g, 3] = 0.0
            if model.geom_matid[g] >= 0:
                model.geom_matid[g] = -1
    receipt = json.loads((a.episode / "receipt.json").read_text())
    case = json.loads(Path(receipt["case_path"]).read_text())
    qpos = np.load(a.episode / "privileged/physics.npz")["qpos"]
    truth = [json.loads(l) for l in (a.episode / "privileged/truth.jsonl").read_text().splitlines()]
    handle = handle_track(a.episode, len(qpos))
    data = mujoco.MjData(model)
    body = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    keep = {model.body_rootid[body("robot_0/")], model.body_rootid[body(case["target"])]}
    obj = receipt.get("object")
    if obj:
        keep.add(model.body_rootid[body(obj)])
    protected = {g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] in keep}
    visible = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    base_body, torso = body("robot_0/base"), body("robot_0/link_torso_5")
    renderer = mujoco.Renderer(model, a.height, a.width)
    camera, option = mujoco.MjvCamera(), mujoco.MjvOption()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    for group in range(6):
        option.geomgroup[group] = 1 if group < 3 else 0
    a.output.mkdir(parents=True, exist_ok=True)
    group = model.geom_group.copy()
    log = []
    for shot in json.loads(a.shots.read_text()):
        r = shot["row"]
        data.qpos[:] = qpos[r]
        mujoco.mj_forward(model, data)
        robot = data.xpos[base_body].copy()
        yaw = float(truth[r]["base"][2])
        other = {"robot": robot, "door": handle[r], "object": data.xpos[body(obj)] if obj else robot}[shot.get("focus", "robot")]
        w = shot.get("weight", .5) if shot.get("focus", "robot") != "robot" else 0.
        center = (1 - w) * robot + w * np.asarray(other)
        center[2] = shot.get("height", .8)
        # MuJoCo azimuth = viewing direction. "az_from": "yaw" -> relative to the robot heading (0 = from behind);
        # "focus" -> relative to the direction from the robot to the door handle / object (0 = looking over the robot at it)
        ref = np.degrees(yaw) if shot.get("az_from", "yaw") == "yaw" else \
            np.degrees(np.arctan2(other[1] - robot[1], other[0] - robot[0]))
        az = ref + shot.get("side", 35)
        el = shot.get("elevation", -35)
        forward = np.array([np.cos(np.radians(el)) * np.cos(np.radians(az)),
                            np.cos(np.radians(el)) * np.sin(np.radians(az)), np.sin(np.radians(el))])
        eye = center - shot.get("distance", 3.) * forward
        points = [robot + [0, 0, .3], data.xpos[torso], center, np.asarray(other)]
        model.geom_group[:] = group
        for g in occluders(mujoco, model, data, eye, points, protected, visible):
            model.geom_group[g] = 5
        camera.lookat[:] = center
        camera.azimuth, camera.elevation, camera.distance = az, el, shot.get("distance", 3.)
        renderer.update_scene(data, camera, option)
        imageio.imwrite(a.output / f"{shot['name']}.png", renderer.render())
        log.append(dict(shot, skill=truth[r].get("skill"), action_count=truth[r].get("action_count")))
        print(shot["name"], "row", r, truth[r].get("skill"), flush=True)
    model.geom_group[:] = group
    (a.output / "shots_rendered.json").write_text(json.dumps(dict(episode=str(a.episode), scene=str(a.scene), shots=log), indent=1) + "\n")


if __name__ == "__main__":
    main()
