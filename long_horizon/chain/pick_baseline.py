"""Pick baseline: run the multitask MolmoBot RB-Y1 policy on released pick initial states.

Answers one question before building the chain: does the same checkpoint we use for
doors pick objects in these houses when started the way its training data starts?

    python -m long_horizon.chain.pick_baseline select --out rows.jsonl --count 30
    python -m long_horizon.chain.pick_baseline run --rows rows.jsonl --index 0 --output DIR

`run` needs one allocated GPU (EGL rendering + policy).
"""
import argparse
import base64
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np

STORE = Path("/bigtemp/xna8aw/long-horizon-policy-learning")
ASSETS = STORE / "cache/molmo-spaces-resources"
CHECKPOINT = STORE / "artifacts/models/pretrained/molmobot_rby1_multitask"
PICK_ROWS = STORE / "datasets/molmobot/pick"


def export_pick(row, seed=42):
    """Released RB-Y1 pick H5 row -> native EpisodeSpec dict (initial state only)."""
    import copy
    import xml.etree.ElementTree as ET
    import h5py
    from navigation_opening.source_episodes import ConfigReader, plain, native_schema
    from navigation_opening.missions import digest
    path = Path(row["dataset_root"]) / row["h5"]
    with h5py.File(path, "r") as source:
        raw = source[row["trajectory"]]["obs_scene"][()]
    scene = json.loads((raw if isinstance(raw, bytes) else raw.tobytes()).decode().rstrip("\0"))
    config = plain(ConfigReader(io.BytesIO(base64.b64decode(scene["frozen_config"]))).load())
    if config["task_cls_str"].split(".")[-1] != "PickTask" or config["robot_config"]["name"] != "rby1m":
        raise ValueError("Expected a released RB-Y1 pick initial configuration")
    task = copy.deepcopy(config["task_config"])
    task.update(task_cls="molmo_spaces.tasks.pick_task.PickTask", task_type="pick")
    matches = []
    for family in ("procthor-objaverse", "procthor-10k", "holodeck-objaverse"):
        split = row["source_split"]
        found = sorted((ASSETS / "scenes" / f"{family}-{split}").glob(f"*/{split}_{row['house']}_ceiling.xml"))
        if not found:
            continue
        xml = found[-1]
        bodies = {node.get("name") for node in ET.parse(xml).getroot().iter("body")}
        missing = set(task.get("object_poses", {})) - bodies - set(task.get("added_objects", {}))
        if task["pickup_obj_name"] in bodies and not missing:
            matches.append(dict(family=family, path=str(xml.resolve()), sha256=digest(xml)))
    if len(matches) != 1:
        raise ValueError(f"Expected one cached scene matching the source bodies; found {len(matches)}")
    fields = ("name", "reference_body_names", "camera_offset", "lookat_offset", "camera_quaternion", "fov", "record_depth")
    cameras = [dict(type="robot_mounted", **{k: copy.deepcopy(c[k]) for k in fields if k in c})
               for c in config["camera_config"]["cameras"]]
    mods = {k: copy.deepcopy(task.get(k, [] if k == "removed_objects" else {}))
            for k in ("added_objects", "object_poses", "removed_objects")}
    refer = {k: v for k, v in (task.get("referral_expressions") or {}).items() if isinstance(v, str)}
    value = dict(house_index=row["house"], scene_dataset=matches[0]["family"], data_split=row["source_split"],
                 seed=seed, robot=dict(robot_name="rby1m", init_qpos=config["robot_config"]["init_qpos"]),
                 img_resolution=[1024, 576], cameras=cameras, scene_modifications=mods, task=task,
                 language=dict(task_description=scene.get("task_description", row["task_description"]),
                               referral_expressions=refer))
    return native_schema().model_validate(value).model_dump(exclude_none=True), matches[0]


def select(out, count, seed):
    """Valid recorded successes, preferring houses used by our door development/calibration cases."""
    rows = [json.loads(l) for l in open(PICK_ROWS / "train_trajectories.jsonl")]
    rows = [r for r in rows if r.get("valid_trajectory_mask") and r.get("recorded_success")]
    rng = random.Random(seed)
    rng.shuffle(rows)
    picked, houses = [], set()
    for r in rows:  # one row per house for diversity
        if r["house"] in houses:
            continue
        try:
            export_pick(r)
        except Exception as error:  # scene not cached or bodies differ
            print("skip", r["house"], r["trajectory"], type(error).__name__, str(error)[:80])
            continue
        houses.add(r["house"]); picked.append(r)
        if len(picked) == count:
            break
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in picked))
    print(f"selected {len(picked)} rows from {len(houses)} houses -> {out}")


def planar(task_cfg):
    base, obj = np.asarray(task_cfg["robot_base_pose"]), np.asarray(task_cfg["pickup_obj_start_pose"])
    w, x, y, z = base[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    d = obj[:2] - base[:2]
    heading = np.degrees(abs((np.arctan2(d[1], d[0]) - yaw + np.pi) % (2 * np.pi) - np.pi))
    return float(np.linalg.norm(d)), float(heading), float(obj[2])


def run(rows, index, output, budget, seed, video):
    row = [json.loads(l) for l in open(rows)][index]
    spec_dict, scene = export_pick(row, seed)
    run_spec(spec_dict, f"h{row['house']}_{row['trajectory']}", output, budget, seed, video, dict(row=row, scene=scene))


def chain_spec(chain_path, seed):
    """Pick episode in a chain case's house: robot at the chain's pick pose, door episode's object poses."""
    import copy
    chain = json.loads(Path(chain_path).read_text())
    if chain.get("state") != "ready":
        raise ValueError("Chain case is not ready")
    from navigation_opening.missions import load
    _, episode_path = load(chain["source_case"])
    door = json.loads(Path(episode_path).read_text())
    spec = copy.deepcopy(door)
    x, y, yaw = chain["pick_pose"]
    start = list(chain["object_pose"])
    goal = start[:2] + [start[2] + .05] + start[3:]
    words = chain["object_words"]
    spec["task"] = dict(task_cls="molmo_spaces.tasks.pick_task.PickTask", task_type="pick",
                        added_objects=door["task"].get("added_objects", {}), object_poses=door["task"].get("object_poses", {}),
                        referral_expressions={"pickup_obj_name": words}, pickup_obj_name=chain["object"],
                        pickup_obj_start_pose=start, pickup_obj_goal_pose=goal, succ_pos_threshold=.01,
                        robot_base_pose=[x, y, 0., math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])
    # The sampler applies robot.init_qpos after placing the base; the base group holds world (x, y, yaw), so it must
    # match robot_base_pose or the base controller drives the robot back to the door episode's start.
    spec["robot"]["init_qpos"]["base"] = [x, y, yaw]
    spec["language"] = dict(task_description=f"Pick up the {words}", referral_expressions={"pickup_obj_name": words})
    spec["seed"] = seed
    from navigation_opening.source_episodes import native_schema
    return native_schema().model_validate(spec).model_dump(exclude_none=True), chain


def run_spec(spec_dict, name, output, budget, seed, video, meta):
    import torch
    from navigation_opening.native import select_allocated_egl_device
    out = Path(output) / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print("exists", out); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = select_allocated_egl_device()
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
    from molmo_spaces.tasks.task import BaseMujocoTask
    from olmo.eval.configure_molmo_spaces import MolmoBotRBY1PickPnPEvalConfig
    (out / "episode.json").write_text(json.dumps(spec_dict))
    spec = EpisodeSpec.model_validate(spec_dict)
    config = MolmoBotRBY1PickPnPEvalConfig()
    config.seed, config.task_horizon, config.terminate_upon_success = seed, budget + 1, False
    config.num_workers, config.use_wandb, config.output_dir = 1, False, out / "native"
    config.scene_dataset, config.data_split = spec.scene_dataset, spec.data_split
    config.task_sampler_config.house_inds = [spec.house_index]
    for flag in ("randomize_lighting", "randomize_textures", "randomize_dynamics"):
        setattr(config.task_sampler_config, flag, False)
    config.policy_config.checkpoint_path = str(CHECKPOINT)
    started = time.time()
    sampler = JsonEvalTaskSampler(config, spec)
    frames, result = [], dict(meta, device=device, budget=budget, seed=seed)
    try:
        task = sampler.sample_task(house_index=spec.house_index)
        if task is None:
            raise RuntimeError("Native sampler did not create the pick episode")
        policy = config.policy_config.policy_cls(config, task)
        policy.reset()
        BaseMujocoTask.register_policy(task, policy)
        observations, _ = task.reset()
        observation = observations[0]
        result["instruction"] = task.get_task_description()
        result["distance_m"], result["heading_deg"], result["object_z"] = planar(spec_dict["task"])
        success_at = None
        for step in range(budget):
            if video and step % 2 == 0:
                frames.append(np.asarray(observation["head_camera"]))
            action = policy.get_action(observation)
            observations, _, terminated, truncated, _ = task.step(action)
            observation = observations[0]
            if task.judge_success():
                success_at = step + 1
                break
            if any(terminated) or any(truncated):
                break
        info = task.get_info()[0] if hasattr(task, "get_info") else {}
        result.update(success=success_at is not None, steps=success_at or step + 1,
                      info={k: (float(v) if isinstance(v, (int, float, np.floating, np.bool_)) else str(v)[:80])
                            for k, v in (info or {}).items()},
                      elapsed_s=round(time.time() - started, 1), technical_error=None)
    except Exception as error:
        import traceback
        result.update(success=False, technical_error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()[-3000:])
    finally:
        sampler.close()
    if frames:
        import imageio
        imageio.mimwrite(out / "head_camera.mp4", frames, fps=5)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result.get(k) for k in ("success", "steps", "instruction", "distance_m", "heading_deg", "technical_error")}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True); s.add_argument("--count", type=int, default=30)
    s.add_argument("--seed", type=int, default=20261129)
    r = sub.add_parser("run"); r.add_argument("--rows", required=True); r.add_argument("--index", type=int, required=True)
    r.add_argument("--output", required=True); r.add_argument("--budget", type=int, default=400)
    r.add_argument("--seed", type=int, default=20261129); r.add_argument("--video", action="store_true")
    c = sub.add_parser("run-chain"); c.add_argument("--chains", required=True, help="text file, one chain.json path per line")
    c.add_argument("--index", type=int, required=True); c.add_argument("--output", required=True)
    c.add_argument("--budget", type=int, default=400); c.add_argument("--seed", type=int, default=20261129)
    c.add_argument("--video", action="store_true")
    a = p.parse_args()
    if a.cmd == "select":
        select(a.out, a.count, a.seed)
    elif a.cmd == "run":
        run(a.rows, a.index, a.output, a.budget, a.seed, a.video)
    else:
        path = [l.strip() for l in open(a.chains) if l.strip()][a.index]
        spec, chain = chain_spec(path, a.seed)
        run_spec(spec, chain["case"], a.output, a.budget, a.seed, a.video, dict(chain=chain))


if __name__ == "__main__":
    main()
