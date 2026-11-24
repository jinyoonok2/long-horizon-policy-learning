"""Opening-only examples: real MolmoBot rollouts from LRL, and unused MolmoBot demonstrations.

Queries start only once six seconds of opening history exist, so a truncated
history cannot identify the source. Sources are read-only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import random
import h5py
import numpy as np
from ..core.contracts import CONTINUE, FINISH, Goal
from ..core.packet import CAMERAS, JOINTS, build, validate
from ..tasks.nav_open_door import TASK
from .demos import GOAL_TEXT, decode_text, live_instruction, save_video_frames
from .labels import Rules, label_episode

ROLLOUTS = Path("/bigtemp/xna8aw/nav_door/eval/robustness/opening_yaw_20261105/rollouts")
ROLLOUT_HOUSES = (1, 16, 22, 25, 37)   # moved from LRL development to training
FIRST, LIVE_LIMIT = 60, 500


def pick(labelled, caps, rng):
    chosen = []
    for command, cap in caps.items():
        pool = [x for x in labelled if x[2] == command]
        rng.shuffle(pool)
        chosen += pool[:cap]
    return sorted(chosen)


def rollout_queries(h5, traj):
    """Hindsight labels within the live opening budget; None if not usable."""
    with h5py.File(h5, "r") as f:
        t = f[traj]
        success = t["success"][:].astype(bool)
        count = min(len(success), LIVE_LIMIT + 1)
        truth = []
        for i in range(count):
            door, info = decode_text(t["obs/extra/door_state"][i]), decode_text(t["obs/extra/task_info"][i])
            truth.append(dict(action_count=i, skill="open", success=bool(success[i]),
                              opening_fraction=float(door["opening_percentage"][0]), grasped=bool(info["handle_grasped"]),
                              ready=False, at_goal=False, approach_distance_m=0., approach_yaw_error=0., recovered=False))
    if success.any() and not success[:count].any():
        return None, "succeeds_after_live_budget"
    queries = [dict(meta=dict(decision=i // 5, action_count=i, skill="open", skill_actions=i, activation=1))
               for i in range(0, count, TASK.cadence)]
    return [(q["meta"]["action_count"], q["meta"]["action_count"], c, reason)
            for q, (c, reason) in zip(queries, label_episode(queries, truth, Rules()))
            if c is not None and q["meta"]["action_count"] >= FIRST], None


def demo_queries(success):
    anchor = success % TASK.cadence
    return [(f, f - anchor, FINISH if f >= success else CONTINUE, "recorded_teacher")
            for f in range(anchor + TASK.cadence, success + 1, TASK.cadence) if f - anchor >= FIRST]


def import_case(job, root):
    root, rng = Path(root), random.Random(f"20261124:{job['source']}:{job['case_id']}")
    if job["source"] == "lrl_rollouts":
        labelled, problem = rollout_queries(job["h5"], job["traj"])
        if labelled is None:
            return [], problem
        chosen = pick(labelled, {CONTINUE: 5, FINISH: 2, "recover": 4}, rng)
    else:
        chosen = pick(demo_queries(job["success"]), {CONTINUE: 4, FINISH: 1}, rng)
    if not chosen:
        return [], "no_usable_query"
    full = {c[0] for c in chosen}
    head = {f - o for f in full for o in TASK.history_offsets}
    with h5py.File(job["h5"], "r") as f:
        qpos = f[job["traj"]]["obs/agent/qpos"]
        joints = {i: {k: decode_text(qpos[i])[k] for k in JOINTS} for i in head}
    relative = Path("demos") / job["source"] / job["case_id"]
    if (root / relative).exists():
        raise FileExistsError(root / relative)
    save_video_frames(job["videos"], head, full, root / relative)
    rows = []
    for frame, elapsed, command, reason in chosen:
        frames = [dict(age_actions=o, joints=joints[frame - o],
                       cameras={n: str(relative / f"{frame - o:06d}_{n}.jpg") for n in (CAMERAS if o == 0 else CAMERAS[:1])})
                  for o in TASK.history_offsets]
        packet = build(TASK, Goal(live_instruction(job["instruction"]), GOAL_TEXT), frames, "open", elapsed, ["navigate"])
        validate(packet, TASK)
        rows.append(dict(task=TASK.name, partition="train", house=job["house"], episode=job["case_id"],
                         origin=job["source"], query=frame, target=dict(command=command), label_reason=reason, inputs=packet))
    return rows, None


def rollout_jobs():
    jobs = []
    for arm in ("pretrained_seed42", "pretrained_seed43", "pretrained_seed44"):
        for path in sorted((ROLLOUTS / arm).glob("shard_*/results.json")):
            for r in json.loads(path.read_text()):
                if r["status"] != "completed" or r["house"] not in ROLLOUT_HOUSES:
                    continue
                with h5py.File(r["model_h5"], "r") as f:
                    trajs = [k for k in f if k.startswith("traj_")]
                    instruction = decode_text(f[trajs[0]]["obs_scene"][()])["task_description"]
                folder = Path(r["model_h5"]).parent
                videos = {c: str(next(folder.glob(f"episode_*_{c}_batch_*.mp4"))) for c in CAMERAS}
                if len(trajs) != 1:
                    raise ValueError("Expected one trajectory per rollout")
                jobs.append(dict(source="lrl_rollouts", case_id=f"{arm}_{r['index']:04d}", house=f"lrl601:{r['house']}",
                                 h5=r["model_h5"], traj=trajs[0], videos=videos, instruction=instruction))
    return jobs


def unused_rows(root):
    """One valid demonstration per MolmoBot house PAP has never used."""
    root = Path(root)
    used = {int(r["house"]) for r in csv.DictReader((root / "sources/pap_provenance/attempts.csv").open())}
    inventory = Path(json.loads((root / "dataset.json").read_text())["molmobot_inventory"])
    houses = {}
    for line in inventory.open():
        r = json.loads(line)
        if r["house"] not in used and r["valid_trajectory_mask"] is True and r["recorded_success"]:
            houses.setdefault(r["house"], []).append(dict(r, dataset_root=str(inventory.resolve().parent)))
    key = lambda r: hashlib.sha256(f"20261124:{r['house']}:{r['h5']}:{r['trajectory']}".encode()).hexdigest()
    return [min(v, key=key) for _, v in sorted(houses.items())]


def demo_jobs(root):
    jobs = []
    for r in unused_rows(root):
        h5 = Path(r["dataset_root"]) / r["h5"]
        number, batch = int(r["trajectory"].split("_")[1]), h5.stem.replace("trajectories_", "")
        videos = {c: str(h5.parent / f"episode_{number:08d}_{c}_{batch}.mp4") for c in CAMERAS}
        jobs.append(dict(source="molmobot_demos", case_id=f"molmobot_{r['house']:06d}", house=f"pap_success270:{r['house']}",
                         h5=str(h5), traj=r["trajectory"], videos=videos, instruction=r["task_description"],
                         success=r["first_success_frame"]))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", choices=("lrl_rollouts", "molmobot_demos"), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    output = a.root / f"demos/{a.source}.rows.jsonl"
    if output.exists():
        raise FileExistsError(output)
    jobs = rollout_jobs() if a.source == "lrl_rollouts" else demo_jobs(a.root)
    jobs = jobs[:a.limit] if a.limit else jobs
    rows, errors, skipped = [], [], {}
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(import_case, j, str(a.root)): j for j in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                found, problem = f.result()
                rows += found
                if problem:
                    skipped[problem] = skipped.get(problem, 0) + 1
            except Exception as error:
                errors.append(dict(case_id=futures[f]["case_id"], error=f"{type(error).__name__}: {error}"))
            if n % 100 == 0:
                print(n, len(jobs), len(errors), flush=True)
    rows.sort(key=lambda r: (r["episode"], r["query"]))
    text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    output.write_text(text)
    counts, episodes, houses = {}, {}, {}
    for r in rows:
        c = r["target"]["command"]
        counts[c] = counts.get(c, 0) + 1
        episodes.setdefault(c, set()).add(r["episode"])
        houses.setdefault(c, set()).add(r["house"])
    summary = dict(jobs=len(jobs), rows=len(rows), counts=counts, episodes={k: len(v) for k, v in episodes.items()},
                   houses={k: len(v) for k, v in houses.items()}, skipped=skipped, errors=errors,
                   rows_sha256=hashlib.sha256(text.encode()).hexdigest())
    (a.root / f"demos/{a.source}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
