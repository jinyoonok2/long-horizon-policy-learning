"""Released MolmoBot RB-Y1 pick demonstrations as nav_open_pick `pick` decisions.

The pretrained pick skill succeeds rarely at our chain pick poses, so the chain episodes hold few successful picks.
Like the opening-only demonstrations of the door study, the released pick trajectories (head + wrist video, joints,
per-frame success) supply the pick segment: `continue` while the object is not yet lifted, `finish` once the
recorded success flag is set. The grid is anchored on the first success frame, so the switch is an ordinary query.

    python -m long_horizon.chain.pick_demos --output datasets/long_horizon/chain_01/episodes/pick_demos
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import h5py
from ..core.contracts import CONTINUE, FINISH, Goal
from ..core.packet import CAMERAS, JOINTS, build, validate
from ..dataset.demos import decode_text, save_video_frames
from ..tasks.nav_open_pick import TASK

SOURCE = Path("/bigtemp/xna8aw/long-horizon-policy-learning/datasets/molmobot/pick")
SPLIT = Path("/bigtemp/xna8aw/long-horizon-policy-learning/datasets/long_horizon/long_horizon_01/split.json")
PREVIOUS = ["navigate", "open", "traverse"]


def jobs():
    split = json.loads(SPLIT.read_text())
    held = set(split["pap"]["development"]) | set(split["pap"]["calibration"])
    found = []
    for name in ("train", "val"):
        for line in (SOURCE / f"{name}_trajectories.jsonl").open():
            r = json.loads(line)
            if not (r.get("recorded_success") and r.get("valid_trajectory_mask")):
                continue
            if name == "train" and r["house"] in held:
                continue    # same ProcTHOR-Objaverse train houses as the chain evaluation
            found.append(dict(r, split=name, case_id=f"pick_{name}_{r['house']}_{Path(r['h5']).stem}_{r['trajectory']}"))
    return found


def import_demo(job, out, keep, seed):
    rng = random.Random(f"{seed}:{job['case_id']}")
    with h5py.File(SOURCE / job["h5"], "r") as f:
        t = f[job["trajectory"]]
        success = t["success"][:].astype(bool)
        if not success.any():
            raise ValueError("No success frame")
        first = int(success.argmax())
        start = first % TASK.cadence
        frames = list(range(start, len(success), TASK.cadence))
        rows = [dict(frame=i, command=FINISH if success[i] else CONTINUE) for i in frames]
        finish = [r for r in rows if r["command"] == FINISH]
        negatives = [r for r in rows if r["command"] == CONTINUE]
        hard = [r for r in negatives if 0 < first - r["frame"] <= 15]
        rest = [r for r in negatives if r not in hard]
        rng.shuffle(rest)
        rows = sorted(finish + hard + rest[:max(0, keep - len(hard))], key=lambda r: r["frame"])
        head = {r["frame"] - o for r in rows for o in TASK.history_offsets if r["frame"] - o >= start}
        full = {r["frame"] for r in rows}
        qpos = t["obs/agent/qpos"]
        joints = {i: {k: decode_text(qpos[i])[k] for k in JOINTS} for i in head | full}
    folder = Path(out) / job["case_id"]
    if folder.exists():
        raise FileExistsError(folder)
    save_video_frames({c: SOURCE / job["videos"][c]["path"] for c in CAMERAS}, head | full, full, folder)
    words = job["task_description"].removeprefix("Pick up the ").strip()
    door = rng.choice(("Push", "Pull"))
    goal = Goal(f"{door} the door open, go through, and pick up the {words}", f"the door, then the {words}")
    result = []
    for r in rows:
        history = []
        for offset in TASK.history_offsets:
            i = r["frame"] - offset
            if i >= start:
                names = CAMERAS if offset == 0 else CAMERAS[:1]
                history.append(dict(age_actions=offset, joints=joints[i],
                                    cameras={n: f"chain/pick_demos/{job['case_id']}/{i:06d}_{n}.jpg" for n in names}))
        packet = build(TASK, goal, history, "pick", r["frame"] - start, PREVIOUS)
        validate(packet, TASK)
        result.append(dict(task=TASK.name, partition="train", house=f"molmobot_pick_{job['split']}:{job['house']}",
                           episode=job["case_id"], origin="demo_molmobot_pick", query=r["frame"],
                           target=dict(command=r["command"]), label_reason="recorded_success", inputs=packet))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True, help="image folder; rows go to <output>/rows.jsonl")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keep", type=int, default=8, help="continue examples per demonstration")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if (a.output / "rows.jsonl").exists():
        raise FileExistsError(a.output / "rows.jsonl")
    selected = jobs()[:a.limit] if a.limit else jobs()
    rows, errors = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(import_demo, j, str(a.output), a.keep, 20261201): j for j in selected}
        for number, f in enumerate(as_completed(futures), 1):
            try:
                rows += f.result()
            except Exception as error:
                errors.append(dict(case_id=futures[f]["case_id"], error=f"{type(error).__name__}: {error}"))
            if number % 100 == 0:
                print(number, len(selected), len(errors), flush=True)
    rows.sort(key=lambda r: (r["episode"], r["query"]))
    text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "rows.jsonl").write_text(text)
    counts = {}
    for r in rows:
        counts[r["target"]["command"]] = counts.get(r["target"]["command"], 0) + 1
    summary = dict(demonstrations=len(selected), rows=len(rows), counts=counts, errors=errors[:20],
                   error_count=len(errors), rows_sha256=hashlib.sha256(text.encode()).hexdigest())
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
