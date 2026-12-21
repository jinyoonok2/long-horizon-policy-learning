"""How steadily the expert holds the door handle in recorded chains (reads the dataset only, CPU).

`extract` keeps, for the door-opening steps (policy_phase 100-107) of every chain that gives supervisor examples, the
recorded signals at 10 Hz: both fingers touching the handle, finger gap, gripper pose relative to the door leaf, door
angle and the success test. `report` turns them into measures per chain and a table, so limits can change without
reading the dataset again.

    python -m grasp_check.door extract --dataset chain_wave2_20261208 --output DIR [--houses 143 174] [--part p000]
    python -m grasp_check.door report --input DIR
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
CLOSE, OPEN = 103, 104  # policy_phase: closing the gripper on the handle, moving the door
HZ = 10
OPENED = 0.67  # share of the door's range that counts as open (the task's own test)
SLIP_CM = 2.0  # gripper moved further than this along the handle or door leaf during the hold that opened the door
HELD_SHARE = 0.8  # least share of the door's motion made while both fingers touch the handle
FIELDS = ("step", "phase", "touch", "gap", "offset", "turn", "angle", "opening", "opened", "extent", "side")


def rotation(q: np.ndarray) -> np.ndarray:
    """(n, 4) scalar-first quaternions -> (n, 3, 3)."""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def signals(h5: Path) -> dict | None:
    """Arrays over the opening steps, for the arm the expert used; None without opening steps."""
    import h5py
    from navigation_opening.navdp_training.data import decode
    with h5py.File(h5, "r") as f:
        t = f["traj_0"]
        extra = t["obs/extra"]
        phase = extra["policy_phase"][:]
        steps = np.flatnonzero((phase >= 100) & (phase < 200))
        if not len(steps):
            return None
        a, b = int(steps[0]), int(steps[-1]) + 1
        door = [decode(x) for x in extra["door_state"][a:b]]
        info = [decode(x) for x in extra["task_info"][a:b]]
        qpos = [decode(x) for x in t["obs/agent/qpos"][a:b]]
        base, touch, tcp = extra["robot_base_pose"][a:b], {}, {}
        for side in ("left", "right"):
            touch[side] = extra[f"rby1_{side}_grasp_state"][a:b, 0].astype(bool)
            tcp[side] = extra[f"{side}_tcp_pose"][a:b]
    handle = np.array([d["handle_position"] for d in door], dtype=float)
    hinge = np.array([d["door_position"] for d in door], dtype=float)
    base_r = rotation(base[:, 3:])
    world = {s: base[:, :3] + np.einsum("nij,nj->ni", base_r, tcp[s][:, :3]) for s in tcp}
    side = min(world, key=lambda s: np.linalg.norm(world[s] - handle, axis=1).min())
    along = handle[:, :2] - hinge[:, :2]
    yaw = np.arctan2(along[:, 1], along[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    zero, one = np.zeros_like(c), np.ones_like(c)
    to_leaf = np.stack([c, s, zero, -s, c, zero, zero, zero, one], axis=1).reshape(-1, 3, 3)  # x: hinge -> handle
    gap = np.array([np.abs(q[f"{side}_gripper"]).sum() for q in qpos])
    return dict(step=np.arange(a, b), phase=phase[a:b], touch=touch[side], gap=gap,
                offset=np.einsum("nij,nj->ni", to_leaf, world[side] - handle),
                turn=np.einsum("nij,njk,nkl->nil", to_leaf, base_r, rotation(tcp[side][:, 3:])),
                angle=np.array([d["joint_angle"][0] for d in door], dtype=float),
                opening=np.array([d["opening_percentage"][0] for d in door], dtype=float),
                opened=np.array([bool(i.get("chain_door_opened")) for i in info]),
                extent=np.array(door[0]["handle_extents"], dtype=float), side=np.array(side))


def extract(args, signals=signals):
    from supervisor.export import chains
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    part, rows, errors = f"{args.dataset}_{args.part or 'all'}", [], []
    arrays = {}
    for group, record, stop_at in chains(STORE / "datasets" / args.dataset, set(args.houses or [])):
        key = f"{args.dataset}/house_{record['house_index']}_t{record['trial']:03d}"
        try:
            data = signals(Path(record["h5_path"]))
        except Exception as error:
            errors.append(dict(chain=key, error=f"{type(error).__name__}: {error}"[:300]))
            continue
        if data is None:
            continue
        for name, value in data.items():
            arrays[f"{key}|{name}"] = value
        rows.append(dict(chain=key, group=group, success=bool(record.get("success")), push=record.get("door_push"),
                         object=record.get("pickup_obj_name"), h5=record["h5_path"], stop_at=stop_at))
    np.savez_compressed(out / f"{part}.npz", **arrays)
    (out / f"{part}.json").write_text(json.dumps(dict(rows=rows, errors=errors)) + "\n")
    print(part, len(rows), "chains,", len(errors), "errors", flush=True)


def fill(touch: np.ndarray, longest: int = 3) -> np.ndarray:
    """Touch with gaps of up to `longest` steps closed (the contact flag flickers in a firm grasp)."""
    held, on = touch.copy(), np.flatnonzero(touch)
    for a, b in zip(on, on[1:]):
        if 1 < b - a <= longest + 1:
            held[a:b] = True
    return held


def measure(d: dict) -> dict:
    """One chain: how often the gripper closed, caught and lost the handle, and the hold that opened the door."""
    closing = np.isin(d["phase"], (CLOSE, OPEN))
    edges = np.flatnonzero(np.diff(np.r_[0, closing.astype(int), 0]))
    held, tries = np.zeros(len(closing), bool), list(zip(edges[::2], edges[1::2]))
    for a, b in tries:
        held[a:b] = fill(d["touch"][a:b])
    done = np.flatnonzero(d["opened"] | (d["opening"] >= OPENED))
    end = int(done[0]) if len(done) else len(held) - 1
    tries = [(a, min(b, end + 1)) for a, b in tries if a <= end]
    caught = [bool(d["touch"][a:b].any()) for a, b in tries]
    gain = np.clip(np.diff(d["opening"][:end + 1]), 0, None)
    out = dict(opened=bool(len(done)), side=str(d["side"]), tries=len(tries), caught=sum(caught),
               lost=sum(c and not held[b - 1] for c, (a, b) in zip(caught, tries)), open_s=round((end + 1) / HZ, 1),
               held_share=round(float(gain[held[1:end + 1]].sum() / gain.sum()), 3) if gain.sum() > 0 else None,
               held_at_open=bool(len(done) and held[end]))
    if out["held_at_open"]:
        start = end - int(np.argmin(held[:end + 1][::-1])) + 1 if not held[:end + 1].all() else 0
        off, turn = d["offset"][start:end + 1], d["turn"][start:end + 1]
        cos = (np.einsum("nij,ij->n", turn, turn[0]) - 1) / 2
        out.update(hold_s=round((end + 1 - start) / HZ, 1), slip_cm=round(100 * float(np.linalg.norm(off - off[0], axis=1).max()), 2),
                   turn_deg=round(float(np.degrees(np.arccos(np.clip(cos, -1, 1))).max()), 1), hold_start=int(d["step"][start]),
                   hold_from=round(float(d["opening"][start]), 3))
    out["open_step"] = int(d["step"][end])
    out["kind"] = kind(out)
    return out


def kind(m: dict) -> str:
    if not m["opened"]:
        return "not_opened"
    if not m["held_at_open"]:
        return "opened_not_held"
    if m["held_share"] < HELD_SHARE:  # e.g. pushed most of the way, caught only at the end
        return "opened_partly_held"
    if m["slip_cm"] > SLIP_CM:
        return "opened_slipping"
    return "steady_first_try" if m["tries"] == 1 else "steady_after_retry"


def report(args):
    from collections import Counter
    root, rows, errors = Path(args.input), [], []
    for path in sorted((root / "signals").glob("*.json")):
        meta = json.loads(path.read_text())
        errors += meta["errors"]
        with np.load(path.with_suffix(".npz")) as z:
            for r in meta["rows"]:
                rows.append(dict(r, **measure({n: z[f"{r['chain']}|{n}"] for n in FIELDS})))
    (root / "chains.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    opened = [r for r in rows if r["opened"]]
    held = [r for r in opened if r["held_at_open"]]
    spread = lambda name, use: [round(float(v), 2) for v in np.percentile([r[name] for r in use], (10, 50, 90))]
    summary = dict(chains=len(rows), errors=len(errors), kinds=dict(Counter(r["kind"] for r in rows)),
                   by_group={g: dict(Counter(r["kind"] for r in rows if r["group"] == g)) for g in sorted({r["group"] for r in rows})},
                   by_direction={n: dict(Counter(r["kind"] for r in rows if bool(r["push"]) == v)) for n, v in (("push", True), ("pull", False))},
                   tries=dict(sorted(Counter(min(r["tries"], 6) for r in opened).items())),
                   caught_share=round(sum(r["caught"] for r in rows) / max(1, sum(r["tries"] for r in rows)), 3),
                   lost_share_of_caught=round(sum(r["lost"] for r in rows) / max(1, sum(r["caught"] for r in rows)), 3),
                   percentiles_10_50_90=dict(slip_cm=spread("slip_cm", held), turn_deg=spread("turn_deg", held), hold_s=spread("hold_s", held),
                                             hold_from=spread("hold_from", held),
                                             held_share=spread("held_share", [r for r in opened if r["held_share"] is not None])),
                   limits=dict(opened=OPENED, slip_cm=SLIP_CM, held_share=HELD_SHARE))
    (root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main(extract=extract, report=report):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--dataset", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--houses", type=int, nargs="*")
    e.add_argument("--part")
    r = sub.add_parser("report")
    r.add_argument("--input", required=True, help="folder with signals/ from extract")
    args = parser.parse_args()
    extract(args) if args.cmd == "extract" else report(args)


if __name__ == "__main__":
    main()
