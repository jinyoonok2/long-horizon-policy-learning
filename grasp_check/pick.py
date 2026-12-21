"""How steadily the expert holds the object in recorded chains (reads the dataset only, CPU).

Same two steps as `grasp_check.door`, for the pick steps (policy_phase >= 200 and the end). v1 has no usable finger
contact with the object (`grasp_state_pickup_obj` stays empty while the object hangs in the hand) and no object pose, so
a hold is read from the task's own test (`object_lifted`: raised and touching nothing but the robot) and from the finger
gap: a gap that changes during the hold means the object moves in the hand. Sliding along the fingers at a constant gap
is not seen, and the recording ends about 2 s after the lift.

    python -m grasp_check.pick extract --dataset chain_wave2_20261208 --output DIR [--houses 143 174] [--part p000]
    python -m grasp_check.pick report --input DIR
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from grasp_check.door import HZ, extract, fill, main

GRASP, LIFT, DONE = 201, 202, 7  # policy_phase: closing the gripper, lifting, chain finished
OPEN_GAP = 0.09  # finger gap (m) of an open gripper
GAP_MOVE_CM = 0.5  # the gap changed more than this during the hold
MIN_HOLD_S = 1.0  # shorter holds are not judged
FIELDS = ("step", "phase", "lifted", "gap", "side")


def signals(h5: Path) -> dict | None:
    """Arrays from the first pick step to the end, for the arm that closes; None without pick steps."""
    import h5py
    from navigation_opening.navdp_training.data import decode
    with h5py.File(h5, "r") as f:
        t = f["traj_0"]
        phase = t["obs/extra/policy_phase"][:]
        steps = np.flatnonzero((phase >= 200) & (phase < 300))
        if not len(steps):
            return None
        a, b = int(steps[0]), len(phase)
        info = [decode(x) for x in t["obs/extra/task_info"][a:b]]
        qpos = [decode(x) for x in t["obs/agent/qpos"][a:b]]
    gap = {s: np.array([np.abs(q[f"{s}_gripper"]).sum() for q in qpos]) for s in ("left", "right")}
    side = max(gap, key=lambda s: float(np.ptp(gap[s])))  # the arm whose gripper moves
    return dict(step=np.arange(a, b), phase=phase[a:b], lifted=np.array([bool(i.get("object_lifted")) for i in info]),
                gap=gap[side], side=np.array(side))


def runs(on: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def measure(d: dict, stop_at: int | None = None) -> dict:
    """One chain: how often the gripper closed for the object, and whether the last lift held to the end."""
    use = d["step"] <= (stop_at if stop_at is not None else d["step"][-1])
    if not use.any():
        return dict(kind="pick_not_used")
    phase, gap, lifted = d["phase"][use], d["gap"][use], fill(d["lifted"][use])
    tries = [(a, b) for a, b in runs(np.isin(phase, (GRASP, LIFT))) if gap[a:b].min() < OPEN_GAP]
    holds = runs(lifted)
    out = dict(side=str(d["side"]), tries=len(tries), lifts=len(holds), lifted=bool(lifted[-1]), pick_s=round(len(phase) / HZ, 1),
               end_gap_cm=round(100 * float(gap[-1]), 2))
    if out["lifted"]:
        a, b = holds[-1]
        settled = gap[min(a + 3, b - 1):b]
        out.update(hold_s=round((b - a) / HZ, 1), gap_move_cm=round(100 * float(np.ptp(settled)), 2), hold_start=int(d["step"][use][a]),
                   lost_s=round(sum(y - x for x, y in holds[:-1]) / HZ, 1))
    out["end_step"] = int(d["step"][use][-1])
    out["kind"] = kind(out)
    return out


def kind(m: dict) -> str:
    if not m["lifted"]:
        return "lost_after_lift" if m["lifts"] else "never_lifted"
    if m["hold_s"] < MIN_HOLD_S:
        return "lifted_too_short_to_judge"
    if m["gap_move_cm"] > GAP_MOVE_CM:
        return "lifted_moving_in_hand"
    return "steady_first_try" if m["tries"] <= 1 else "steady_after_retry"


def report(args):
    root, rows, errors = Path(args.input), [], []
    for path in sorted((root / "signals").glob("*.json")):
        meta = json.loads(path.read_text())
        errors += meta["errors"]
        with np.load(path.with_suffix(".npz")) as z:
            rows += [dict(r, **measure({n: z[f"{r['chain']}|{n}"] for n in FIELDS}, r["stop_at"])) for r in meta["rows"]]
    (root / "chains.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = [r for r in rows if r["kind"] != "pick_not_used"]
    up = [r for r in rows if r["lifted"]]
    spread = lambda name: [round(float(v), 2) for v in np.percentile([r[name] for r in up], (5, 10, 50, 90, 95))]
    summary = dict(chains=len(rows), errors=len(errors), kinds=dict(Counter(r["kind"] for r in rows)),
                   by_group={g: dict(Counter(r["kind"] for r in rows if r["group"] == g)) for g in sorted({r["group"] for r in rows})},
                   by_result={str(v): dict(Counter(r["kind"] for r in rows if r["success"] == v)) for v in (True, False)},
                   tries={str(v): dict(sorted(Counter(min(r["tries"], 6) for r in rows if r["lifted"] == v).items())) for v in (True, False)},
                   lifted_and_lost_before=sum(r["lifts"] > 1 for r in up),
                   percentiles_5_10_50_90_95={n: spread(n) for n in ("hold_s", "gap_move_cm", "end_gap_cm", "pick_s")},
                   limits=dict(gap_move_cm=GAP_MOVE_CM, min_hold_s=MIN_HOLD_S, open_gap=OPEN_GAP))
    (root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(lambda args: extract(args, signals), report)
