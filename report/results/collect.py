"""Collect every result used in the CoRL report from the per-run records (result.json / summary.json) into CSV
tables and one results.json. Nothing is copied from slides or notes: each number is recounted here.

Success intervals: Wilson 95%. Paired comparisons (same cases, same seed): two-sided exact McNemar.

    python3 collect.py          # writes the CSV files and results.json next to this script
"""
import csv
import json
from math import comb, sqrt
from pathlib import Path

OUT = Path(__file__).resolve().parent
A = Path("/bigtemp/xna8aw/part-aware-policy-learning/artifacts")
EV, CH = A / "evaluations/long_horizon", A / "evaluations/long_horizon_chain"


def wilson(s, n, z=1.96):
    if not n:
        return None, None
    p, d = s / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def mcnemar(a, b):
    """a, b: {key: bool success}. Returns (pairs, only a, only b, two-sided exact p)."""
    keys = sorted(a.keys() & b.keys())
    x = sum(a[k] and not b[k] for k in keys)
    y = sum(b[k] and not a[k] for k in keys)
    k = x + y
    p = min(1., 2 * sum(comb(k, i) for i in range(min(x, y) + 1)) / 2 ** k) if k else 1.
    return len(keys), x, y, float(f"{p:.3g}")


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def first_open(truth):
    """Base pose relative to the handle on the last record before the opening skill starts."""
    prev = None
    for line in open(truth):
        r = json.loads(line)
        if r.get("skill") == "open":
            return prev or r
        prev = r
    return None


def door_runs(folder, label):
    """{(case, offset): record} for runs '<case>_<label>' and '<case>_<label>_offset' in one evaluation folder."""
    out = {}
    for d in sorted((EV / folder).iterdir()):
        case = "_".join(d.name.split("_")[:2])
        rest = d.name[len(case) + 1:]
        offset = rest.endswith("_offset")
        if (rest[:-7] if offset else rest) != label or not (d / "result.json").exists():
            continue
        ev = json.load(open(d / "result.json")).get("evaluation", {})
        o = first_open(d / "privileged/truth.jsonl") if (d / "privileged/truth.jsonl").exists() else None
        out[case, offset] = dict(success=bool(ev.get("full_success")), false_finish=bool(ev.get("false_finish")),
                                 missed_finish=bool(ev.get("missed_finish")), recovered=bool(ev.get("recovered_success")),
                                 technical=bool(ev.get("technical_error")), opened=o is not None,
                                 handle_d=o and o.get("handle_distance_m"), bearing=o and o.get("handle_bearing_rad"))
    return out


def door_row(table, name, runs, condition, **extra):
    sub = [r for (c, off), r in runs.items() if condition is None or off == (condition == "parking_error")]
    n, s = len(sub), sum(r["success"] for r in sub)
    lo, hi = wilson(s, n)
    row = dict(table=table, arm=name, condition=condition or "pooled", runs=n, success=s, success_rate=round(s / n, 3),
               ci_low=lo, ci_high=hi, false_finish=sum(r["false_finish"] for r in sub),
               missed_finish=sum(r["missed_finish"] for r in sub), recovered_success=sum(r["recovered"] for r in sub),
               technical=sum(r["technical"] for r in sub))
    row.update(extra)
    return row


def main():
    results, rows = {}, []
    # 1. Door task with A* navigation (development 31 houses, normal start + injected parking error).
    astar = {"Fixed schedule": ("live_dev40_20261126_01", "schedule"),
             "Qwen3.5-4B zero-shot": ("live_dev40_20261126_01", "qwen4b_base_ab"),
             "Qwen v1 (LoRA)": ("live_dev40_20261126_01", "qwen4b_trained_ab"),
             "Qwen v2 (LoRA + DAgger)": ("live_dev_v2_20261128_01", "qwen4b_v2_ab")}
    for name, (folder, label) in astar.items():
        runs = door_runs(folder, label)
        for cond in ("normal", "parking_error"):
            rows.append(door_row("door_astar", name, runs, cond, source=f"{folder}/*_{label}"))
    # 2. Door task with NavDP (map-free) navigation; final alignment variants (schedule and v2 supervisor).
    navdp = {("Fixed schedule", "oracle approach pose"): ("live_dev_navdp_20261128_01", "schedule_navdp"),
             ("Qwen v2 (LoRA + DAgger)", "oracle approach pose"): ("live_dev_navdp_20261128_01", "qwen4b_v2_navdp"),
             ("Fixed schedule", "none"): ("live_dev_navdp_noalign_20261129_01", "schedule_navdp_noalign"),
             ("Qwen v2 (LoRA + DAgger)", "none"): ("live_dev_navdp_noalign_20261129_02", "qwen4b_v2_navdp_noalign")}
    for (name, align), (folder, label) in navdp.items():
        runs = door_runs(folder, label)
        for cond in ("normal", "parking_error"):
            rows.append(door_row("door_navdp", name, runs, cond, alignment=align, source=f"{folder}/*_{label}"))
    # 3. Final alignment after NavDP: development 31 + calibration 19 = 50 houses, schedule arm, 100 runs per mode.
    modes = {"none": [("live_dev_navdp_noalign_20261129_01", "schedule_navdp_noalign"),
                      ("live_cal_navdp_align_20261204_01", "schedule_navdp_none")],
             "oracle approach pose": [("live_dev_navdp_20261128_01", "schedule_navdp"),
                                      ("live_cal_navdp_align_20261204_01", "schedule_navdp_approach")],
             "oracle handle (face from 1.2-1.5 m)": [("live_dev_navdp_handle_20261202_01", "schedule_navdp_handle"),
                                                     ("live_cal_navdp_align_20261204_01", "schedule_navdp_handle")],
             "learned handle locator": [("live_dev_navdp_learned_20261202_01", "schedule_navdp_learned"),
                                        ("live_cal_navdp_align_20261204_01", "schedule_navdp_learned")]}
    align = {}
    for mode, parts in modes.items():
        align[mode] = {}
        for folder, label in parts:
            align[mode].update({(folder.split("_")[1],) + k: v for k, v in door_runs(folder, label).items()})
        for cond in ("normal", "parking_error", None):
            rows.append(door_row("alignment_50", mode, {(k[0] + ":" + k[1], k[2]): v for k, v in align[mode].items()}, cond,
                                 source="; ".join(f"{f}/*_{l}" for f, l in parts)))
    write("door_results.csv", rows)
    results["door"] = rows
    tests = []
    names = list(modes)
    for a, b in [(names[3], names[2]), (names[3], names[1]), (names[3], names[0]), (names[2], names[0])]:
        n, x, y, p = mcnemar({k: v["success"] for k, v in align[a].items()}, {k: v["success"] for k, v in align[b].items()})
        tests.append(dict(comparison=f"{a} vs {b}", pairs=n, only_first=x, only_second=y, mcnemar_p=p))
    a_v1 = door_runs("live_dev40_20261126_01", "qwen4b_trained_ab")
    a_v2 = door_runs("live_dev_v2_20261128_01", "qwen4b_v2_ab")
    a_sc = door_runs("live_dev40_20261126_01", "schedule")
    for (na, ra), (nb, rb) in [(("Qwen v2", a_v2), ("Qwen v1", a_v1)), (("Qwen v2", a_v2), ("Fixed schedule", a_sc))]:
        for off in (False, True):
            n, x, y, p = mcnemar({k: v["success"] for k, v in ra.items() if k[1] == off},
                                 {k: v["success"] for k, v in rb.items() if k[1] == off})
            tests.append(dict(comparison=f"A* {na} vs {nb} ({'parking_error' if off else 'normal'})", pairs=n,
                              only_first=x, only_second=y, mcnemar_p=p))
    # Opening pose reached by each alignment mode (distance and bearing to the handle when MolmoBot starts).
    poses = []
    for mode in names:
        for (split, case, off), r in sorted(align[mode].items()):
            if r["opened"] and r["handle_d"] is not None and r["bearing"] is not None:
                poses.append(dict(mode=mode, split=split, case=case, condition="parking_error" if off else "normal",
                                  handle_distance_m=round(r["handle_d"], 3), handle_bearing_rad=round(r["bearing"], 4),
                                  success=int(r["success"])))
    write("alignment_open_poses.csv", poses)
    # 4. Handle locator offline accuracy (held-out calibration and development houses).
    tr = json.load(open(A / "alignment/locator_20261202/training.json"))
    dev = json.load(open(A / "alignment/locator_20261202/eval_development.json"))
    results["locator"] = dict(network=tr["network"], epochs=tr["epochs"], calibration=tr["history"][-1]["val"],
                              development=dev, curve=[dict(epoch=h["epoch"], loss=h["loss"], **h["val"]) for h in tr["history"]])
    write("locator_curve.csv", results["locator"]["curve"])
    # 5. Door -> through -> pick chain (11 evaluation cases x 2 seeds; teacher one seed).
    chain = json.load(open(CH / "eval_chain_20261201/summary.json"))
    crow = []
    for key, v in chain["evaluation"].items():
        arm, cond = key.split("/")
        crow.append(dict(arm=arm, condition=cond, **{k: v[k] for k in ("runs", "door_opened_ever", "through_door_ever",
              "reached_pick_pose_ever", "picked_ever", "full_success", "false_finish", "missed_finish", "honest_stop",
              "correct_report", "recoveries", "technical_error")}))
    write("chain_results.csv", crow)
    results["chain"] = crow
    results["chain_supervisor_training"] = chain["training"]
    write("chain_supervisor_training.csv", [dict(checkpoint=k, macro_f1=v["macro_f1"], false_finish_rate=v["false_finish_rate"],
                                                 finish_f1=v["f1"]["finish"], stop_f1=v["f1"]["stop"])
                                            for k, v in chain["training"].items() if isinstance(v, dict) and "macro_f1" in v])
    # 6. Pick-segment finish decisions (MolmoBot judge as truth).
    seg = json.load(open(CH / "pick_segment_20261202/summary.json"))["truths"]["molmobot"]
    srow = [dict(arm=arm, **{k: v[k] for k in ("runs", "correct_finish", "false_finish", "correct_stop",
                 "missed_finish_stop", "missed_finish_silent", "correct_report", "finish_precision",
                 "finish_recall_over_positive")}, positive_runs=seg["positive_ever"]) for arm, v in seg["table"].items()]
    write("pick_segment_decisions.csv", srow)
    results["pick_segment"] = srow
    # 7. Pick diagnosis: the same multitask MolmoBot policy, 400 actions, seed 20261129, from different starts.
    def picks(folder):
        out = {}
        for p in sorted(folder.glob("*/result.json")):
            r = json.load(open(p))
            out[p.parent.name] = dict(success=bool(r.get("success")), technical=bool(r.get("technical_error")),
                                      distance_m=r.get("distance_m"), heading_deg=r.get("heading_deg"), object_z=r.get("object_z"))
        return out
    P = {"Released training starts (train houses)": picks(CH / "pick_baseline_20261129_01/runs"),
         "Official pick benchmark (held-out houses)": picks(CH / "pick_benchmark_20261204/runs"),
         "Chain targets v3": picks(CH / "pick_at_chain_20261130_02/runs"),
         "Chain targets v6 (used in the chain)": picks(CH / "pick_v7_20261204/runs/v6"),
         "Chain targets v7 (datagen rules)": picks(CH / "pick_v7_20261204/runs/v7"),
         "Benchmark target + door-episode start": picks(CH / "pick_swap_20261204/runs/bench_doorstart"),
         "Chain v6 target + benchmark start": picks(CH / "pick_swap_20261204/runs/chain_benchstart")}
    prow = []
    for name, runs in P.items():
        n, s = len(runs), sum(r["success"] for r in runs.values())
        lo, hi = wilson(s, n)
        prow.append(dict(condition=name, runs=n, success=s, success_rate=round(s / n, 3), ci_low=lo, ci_high=hi,
                         technical=sum(r["technical"] for r in runs.values())))
    write("pick_diagnosis.csv", prow)
    results["pick_diagnosis"] = prow
    # paired pick tests (benchmark rows are paired with chain cases in cases.txt order, see pick_swap_20261204/swap.py)
    bench_rows = [json.loads(l) for l in open(CH / "pick_benchmark_20261204/rows.jsonl")]
    bench_names = [f"b{r['benchmark_index']:04d}_h{r['spec']['house_index']}" for r in bench_rows]
    s = lambda name: {k: v["success"] for k, v in P[name].items()}
    for a, b in [("Chain targets v7 (datagen rules)", "Chain targets v6 (used in the chain)"),
                 ("Benchmark target + door-episode start", "Official pick benchmark (held-out houses)"),
                 ("Chain v6 target + benchmark start", "Chain targets v6 (used in the chain)")]:
        n, x, y, p = mcnemar(s(a), {k: v for k, v in s(b).items() if b != "Official pick benchmark (held-out houses)" or k in bench_names})
        tests.append(dict(comparison=f"pick: {a} vs {b}", pairs=n, only_first=x, only_second=y, mcnemar_p=p))
    write("paired_tests.csv", tests)
    results["paired_tests"] = tests
    (OUT / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    for t in ("door", "chain", "pick_diagnosis", "paired_tests"):
        print("==", t)
        for r in results[t]:
            print("  ", {k: v for k, v in r.items() if k != "source"})


if __name__ == "__main__":
    main()
