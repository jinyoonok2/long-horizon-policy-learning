"""Supervisor training examples from recorded chains (boundary file: simulator truth is read for labels only).

Every example is one moment at which the onboard supervisor would be asked: what the robot has (instruction, current
skill, time in skill, earlier skills, the skill's own report, camera and joint history) and the answer (status of the
current skill, failure reason, next command; push/pull while a door is approached or opened). Label rules agreed on
December 16, 2026.

Chains: successful chains without a retry ("success"), chains with at least one retry after the expert's own failure
("retry", recovered or not), and the door parts of chains that failed only at the pick ("segment", `salvage.json`).

Expert stages -> skills. The recorded stage (`policy_phase`) gives the skill; driving stages are split into `navigate`
and `approach_*` at the first step where the robot's own pose estimate (true pose + localization error, base level) is
within `NEAR_M` of the standing pose. A switch is labelled at the first frame after the skill ended, with the old skill
still current, as at run time.

| moment                                         | status      | reason                  | command            |
| while a skill runs (one per `STRIDE` steps)    | in_progress | none                    | continue           |
| start of the episode                           | none        | none                    | navigate           |
| near the door / near the object                | succeeded   | none                    | approach_door / approach_object |
| at the standing pose                           | succeeded   | none                    | open / pick        |
| door open, expert lets go                      | succeeded   | none                    | navigate           |
| object lifted, episode solved                  | succeeded   | none                    | finish             |
| attempt failed, with a visible sign            | failed      | door_not_open / object_not_held / blocked | recover; stop after 2 recoveries of that kind |
| recovery ended                                 | succeeded   | none                    | navigate or approach_* (what comes next) |
| object fell when it was let go                 | failed      | object_dropped          | stop               |

Visible sign of failure: door, the handle was grasped or the attempt took longer than 95 % of the successful ones
(778 steps); pick, a lift was tried or longer than 198 steps; driving, the skill's own report (stuck). Other failures
(the expert's motion planner gave up while the robot stood still) are left out together with their last `FAIL_TAIL`
steps, and so are failed picks with the object more than `RAISED_M` above its start (it may be in the hand: the lift
test also fails when the object still touches something else). Also left out: the last `SWITCH_TAIL` steps before a switch, the steps between "door open" / "object lifted" and
the end of the skill, the part of a failed attempt beyond the 95 % length, and attempts ended by GPU memory errors.

The skill report (`report`) is the robot's own status text (class D): driving skills and recovery report, `open` and
`pick` have no own check. The exact `skill_steps` is stored for analysis; model input is a coarse time only.

Output: $PART_BASELINE_ROOT/prepared/supervisor/<dataset>/house_<id>_t<trial>.h5 (JPEG bytes, 448 px wide; `steps`,
head camera at every stored step, wrist cameras at example steps, joints) + rows_<part>.jsonl + summary_<part>.json.

    python -m supervisor.export --dataset chain_recovery_20261211 [--houses 1058] [--part p000]
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from onboard.localization import PoseEstimator
from onboard.sensors import xyyaw
from pointing.export import chain_records, house_split, read_frames, video_path

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
HISTORY = (60, 30, 10, 0)  # steps before the moment, as in the course supervisor
CAMERAS = ("head_camera", "wrist_camera_l", "wrist_camera_r")
JOINTS = ("torso", "head", "left_arm", "right_arm", "left_gripper", "right_gripper")
IMAGE_SIZE = (448, 252)
STRIDE, SWITCH_TAIL, FAIL_TAIL = 40, 10, 30
NEAR_M = 1.5
P95_STEPS = dict(open=778, pick=198)
MAX_RECOVERIES, MAX_PREVIOUS = 2, 6
RAISED_M = 0.01  # the lift test's height
HANDLE_HELD, LIFT, DONE = 104, 202, 7
KIND = dict(navigate="pick", approach_object="pick", pick="pick", approach_door="door", open="door")
REASON = dict(open="door_not_open", pick="object_not_held")


def stage_group(phase: int) -> str:
    if phase in (0, 1):
        return "drive_door"
    if phase == 2 or 100 <= phase < 200:
        return "open"
    if phase in (3, 4, 5, 8):
        return "drive_object"
    if phase == 6 or 200 <= phase < 300:
        return "pick"
    if phase == DONE:
        return "done"
    if phase == 10:
        return "recover"
    raise ValueError(f"unexpected policy_phase {phase}")


def stage_runs(phase: np.ndarray) -> list[tuple[str, int, int]]:
    runs = []
    for i, p in enumerate(phase):
        name = stage_group(int(p))
        if runs and runs[-1][0] == name:
            runs[-1][2] = i + 1
        else:
            runs.append([name, i, i + 1])
    return [tuple(r) for r in runs]


def skill_runs(runs, poses, estimates) -> list[dict]:
    """Stages as onboard skills: dict(skill, start, end, stage, last of its stage)."""
    out = []
    for k, (stage, a, b) in enumerate(runs):
        nxt = runs[k + 1][0] if k + 1 < len(runs) else None
        if stage == "done":
            continue
        if stage in ("open", "pick", "recover"):
            out.append(dict(skill=stage, start=a, end=b, stage=stage, next=nxt))
            continue
        arrives = nxt == ("open" if stage == "drive_door" else "pick")
        split = None
        if arrives:
            near = np.linalg.norm(estimates[a:b, :2] - poses[min(b, len(poses) - 1), :2], axis=1) <= NEAR_M
            first = a + (int(np.argmax(near)) if near.any() else b - a - 1)
            split = first if out and out[-1]["skill"] == "recover" else max(first, min(a + 5, b - 1))
        if split is None or split > a:
            out.append(dict(skill="navigate", start=a, end=b if split is None else split, stage=stage,
                            next=nxt if split is None else "approach"))
        if split is not None:
            out.append(dict(skill="approach_door" if stage == "drive_door" else "approach_object", start=split,
                            end=b, stage=stage, next=nxt))
    merged = []  # e.g. driving to the door that goes on to the object without opening
    for s in out:
        if merged and merged[-1]["skill"] == s["skill"] == "navigate":
            merged[-1].update(end=s["end"], stage=s["stage"], next=s["next"])
        else:
            merged.append(dict(s))
    return merged


def label_chain(phase, poses, opened, lifted, *, success: bool, technical_end: bool, seed: int, rng,
                stop_at: int | None = None, rise: dict[int, float] | None = None) -> tuple[list[dict], Counter]:
    """Examples (step, skill, skill_start, previous, report, status, reason, command) and counts of what is left out.
    rise: object height above its start (m) at the recorded end of each failed attempt."""
    dropped, rows = Counter(), []
    total = len(phase) if stop_at is None else stop_at
    estimator = PoseEstimator("base", seed=seed)
    estimates = np.array([estimator.reset(p) if i == 0 else estimator.step(p) for i, p in enumerate(poses)])
    skills = skill_runs(stage_runs(phase), poses, estimates)
    previous, recoveries = [], Counter()

    def add(step, skill, start, report, status, reason, command):
        rows.append(dict(step=int(min(step, len(phase) - 1)), skill=skill, skill_start=int(start),
                         previous_skills=list(previous[-MAX_PREVIOUS:]), report=report, status=status, reason=reason,
                         command=command))

    add(0, "idle", 0, "none", "none", "none", "navigate")
    for k, s in enumerate(skills):
        skill, a, b = s["skill"], s["start"], s["end"]
        if a >= total:
            break
        following = skills[k + 1]["skill"] if k + 1 < len(skills) else None
        kind = ("door" if s["stage"] == "drive_door" else "pick") if skill == "navigate" else KIND.get(skill)
        end_frame = min(b, len(phase) - 1)
        until = b - SWITCH_TAIL  # `continue` examples come from [a, until)
        event = None
        if skill == "recover":
            if following is None:  # it ended here: the object fell off its support when it was let go
                event = None if technical_end else ("done", "failed", "object_dropped", "stop")
            else:
                event = ("done", "succeeded", "none", following)
        elif following is not None and following != "recover":
            if skill == "open" and not opened[end_frame]:
                dropped["switch without an open door"] += 1
            else:
                report = {"navigate": "doorway_blocked" if following == "approach_door" else "arrived",
                          "approach_door": "at_pose", "approach_object": "at_pose"}.get(skill, "no_own_check")
                event = (report, "succeeded", "none", following)
            if skill == "open":
                done = np.flatnonzero(opened[a:b])
                until = min(until, a + int(done[0])) if len(done) else until
        elif skill == "pick" and following is None and success:
            event = ("no_own_check", "succeeded", "none", "finish")
            done = np.flatnonzero(lifted[a:b])
            until = min(until, a + int(done[0])) if len(done) else until
        else:  # a failed attempt
            until = min(b - FAIL_TAIL, a + P95_STEPS.get(skill, b - a))
            attempt = phase[a:b]
            visible = {"open": (attempt == HANDLE_HELD).any(), "pick": (attempt == LIFT).any()}.get(skill, True)
            if following is None and technical_end:
                dropped["technical end"] += 1
            elif (skill == "open" and opened[end_frame]) or (skill == "pick" and lifted[end_frame]):
                dropped["failed attempt, but door open / object lifted"] += 1
            elif skill == "pick" and any(abs(step - b) <= 3 and up > RAISED_M for step, up in (rise or {}).items()):
                dropped["pick failure with the object raised"] += 1
            elif not visible and b - a <= P95_STEPS.get(skill, 0):
                dropped[f"{skill} failure without a visible sign"] += 1
            else:
                report = "stuck" if skill in ("navigate", "approach_door", "approach_object") else "no_own_check"
                event = (report, "failed", REASON.get(skill, "blocked"),
                         "recover" if recoveries[kind] < MAX_RECOVERIES else "stop")
        running = {"navigate": "driving", "approach_door": "moving", "approach_object": "moving",
                   "recover": "recovering"}.get(skill, "no_own_check")
        last = min(until, total)
        if last > a:
            for step in range(a + int(rng.integers(0, min(STRIDE, last - a))), last, STRIDE):
                add(step, skill, a, running, "in_progress", "none", "continue")
        if event is not None and b <= total:
            add(b, skill, a, *event)
        if following == "recover":
            recoveries[kind] += 1
        previous.append(skill)
    return rows, dropped


def read_chain(h5: Path) -> dict:
    import h5py
    from navigation_opening.navdp_training.data import decode
    with h5py.File(h5, "r") as f:
        t = f["traj_0"]
        phase = t["obs/extra/policy_phase"][:]
        info = [decode(x) for x in t["obs/extra/task_info"][:]]
        return dict(phase=phase, poses=np.array([xyyaw(p) for p in t["obs/extra/robot_base_pose"][:]]),
                    opened=np.array([bool(i.get("chain_door_opened")) for i in info]),
                    lifted=np.array([bool(i.get("object_lifted")) for i in info]), qpos=t["obs/agent/qpos"][:])


def chains(dataset: Path, houses) -> list[tuple[str, dict, int | None]]:
    """(group, record, stop_at) of the dataset's chains that give examples."""
    segments, path = {}, dataset / "salvage.json"
    if path.exists():
        segments = {(i["house_index"], i["trial"]): i["rows"][1] for i in json.loads(path.read_text())["items"]}
    out = []
    for _, record in chain_records(dataset, houses):
        attempts = (record.get("chain") or {}).get("attempts") or []
        if any(a.get("retried") for a in attempts):
            out.append(("retry", record, None))
        elif record.get("success"):
            out.append(("success", record, None))
        elif (record["house_index"], record["trial"]) in segments:
            out.append(("segment", record, segments[record["house_index"], record["trial"]]))
    return out


def export_chain(group: str, record: dict, stop_at, out_dir: Path, seed: int) -> tuple[list[dict], Counter]:
    import cv2
    import h5py
    from navigation_opening.navdp_training.data import decode
    h5 = Path(record["h5_path"])
    data = read_chain(h5)
    house, trial = record["house_index"], record["trial"]
    chain = record.get("chain") or {}
    rows, dropped = label_chain(
        data["phase"], data["poses"], data["opened"], data["lifted"], success=bool(record.get("success")),
        technical_end=chain.get("failure_reason") == "gpu_out_of_memory", seed=house * 100 + trial,
        rng=np.random.default_rng([seed, house, trial]), stop_at=stop_at,
        rise={a["fail_step"]: a["object_rise_m"] for a in chain.get("attempts") or []
              if a.get("fail_step") is not None and a.get("object_rise_m") is not None})
    queries = {r["step"] for r in rows}
    stored = sorted({s - h for s in queries for h in HISTORY if s >= h})
    images = {}
    for camera in CAMERAS:
        wanted = set(stored) if camera == "head_camera" else queries
        frames = read_frames(video_path(h5, camera), wanted)
        if set(frames) != wanted:
            raise ValueError(f"{camera} video shorter than the h5 rows: {len(wanted) - len(frames)} frames missing")
        for step, frame in frames.items():
            small = cv2.cvtColor(cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
            images[camera, step] = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].ravel()
    joints = [decode(data["qpos"][s]) for s in stored]
    name = f"house_{house}_t{trial:03d}.h5"
    temporary = out_dir / (name + ".tmp")
    with h5py.File(temporary, "w") as f:
        f.attrs["source_h5"] = str(h5)
        f.create_dataset("steps", data=np.array(stored, dtype=np.int32))
        f.create_dataset("wrist_steps", data=np.array(sorted(queries), dtype=np.int32))
        for camera in CAMERAS:
            steps = stored if camera == "head_camera" else sorted(queries)
            column = f.create_dataset(camera, (len(steps),), dtype=h5py.vlen_dtype(np.uint8))
            for i, step in enumerate(steps):
                column[i] = images[camera, step]
        for key in JOINTS:
            f.create_dataset(f"joints/{key}", data=np.array([j[key] for j in joints], dtype=np.float32))
    temporary.replace(out_dir / name)
    push = record.get("door_push")
    for r in rows:
        start = r.pop("skill_start")
        r.update(dataset=out_dir.name, file=name, group=group, house=house, trial=trial, split=house_split(house),
                 instruction=record["instruction"], skill_steps=r["step"] - start,
                 history=[r["step"] - h for h in HISTORY if r["step"] >= h],
                 door_direction=("push" if push else "pull") if push is not None
                 and (r["skill"] in ("approach_door", "open")) else None)
    return rows, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--houses", type=int, nargs="*")
    parser.add_argument("--part", help="file name suffix (Slurm array task)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out_dir = STORE / "prepared" / "supervisor" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.part or "_".join(map(str, args.houses or ["all"]))
    count, dropped, errors, commands = Counter(), Counter(), [], Counter()
    with (out_dir / f"rows_{suffix}.jsonl.tmp").open("w") as out:
        for group, record, stop_at in chains(STORE / "datasets" / args.dataset, set(args.houses or [])):
            try:
                rows, left_out = export_chain(group, record, stop_at, out_dir, args.seed)
            except Exception as error:  # count and go on; the summary says why
                errors.append(dict(house=record["house_index"], trial=record["trial"], group=group,
                                   error=f"{type(error).__name__}: {error}"[:300]))
                continue
            count[group] += 1
            dropped.update(left_out)
            for r in rows:
                commands[f"{r['skill']}>{r['command']}"] += 1
                out.write(json.dumps(r) + "\n")
    (out_dir / f"rows_{suffix}.jsonl.tmp").replace(out_dir / f"rows_{suffix}.jsonl")
    summary = dict(chains=dict(count), examples=sum(commands.values()), commands=dict(commands), left_out=dict(dropped),
                   errors=errors)
    (out_dir / f"summary_{suffix}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
