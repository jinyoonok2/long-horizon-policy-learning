"""Report charts from ../results/*.csv (run ../results/collect.py first). Writes <name>.pdf (for LaTeX) and
<name>.png (preview) next to this script. Plain style: white background, dark text, hairline grid, one color per
series from a colorblind-checked categorical order, Wilson 95% intervals as thin whiskers.

    $PART_PYTHON make_charts.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
INK, INK2, GRID, REF = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
TRAIN = "#cfcfcf"  # lighter grey: MolmoBot training-data targets
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.family": "Nimbus Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .04, "legend.frameon": False})


def rows(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def bars(ax, x, vals, lo, hi, color, width, labels=True, fmt="{:.0f}", pad=2):
    """Bars with Wilson whiskers; the value label sits above the whisker."""
    ax.bar(x, vals, width, color=color, edgecolor="white", linewidth=1)
    if lo is not None:
        ax.errorbar(x, vals, yerr=[np.maximum(vals - lo, 0), np.maximum(hi - vals, 0)], fmt="none",
                    ecolor=INK2, elinewidth=.8, capsize=2, capthick=.8)
    if labels:
        top = hi if hi is not None else vals
        for xi, v, t in zip(x, vals, top):
            ax.text(xi, t + pad, fmt.format(v), ha="center", va="bottom", fontsize=9.5, color=INK)


def door_astar():
    r = [x for x in rows("door_results.csv") if x["table"] == "door_astar"]
    arms = ["Qwen3.5-4B zero-shot", "Qwen v1 (LoRA)", "Qwen v2 (LoRA + DAgger)", "Fixed schedule"]
    names = ["Zero-shot\nQwen", "Qwen v1", "Qwen v2", "Fixed\nschedule"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, metric, title in zip(axes, ("success", "false_finish"), ("Task success", "False finish (claimed done, door closed)")):
        x = np.arange(len(arms))
        for k, (cond, color, lab) in enumerate((("normal", BLUE, "Normal start"), ("parking_error", ORANGE, "Injected parking error"))):
            sel = [next(v for v in r if v["arm"] == a and v["condition"] == cond) for a in arms]
            n = np.array([int(v["runs"]) for v in sel])
            # counts out of the 31 runs of each start type (the two colors are separate runs)
            val = np.array([int(v[metric]) for v in sel], dtype=float)
            lo = np.array([float(v["ci_low"]) for v in sel]) * n if metric == "success" else None
            hi = np.array([float(v["ci_high"]) for v in sel]) * n if metric == "success" else None
            bars(ax, x + (k - .5) * .34, val, lo, hi, color, .32, fmt="{:.0f}", pad=.6)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 33)
        ax.set_yticks([0, 10, 20, 31])
        ax.set_title(title, fontsize=10.5)
        grid(ax)
    axes[0].set_ylabel("Runs (out of 31)")
    fig.legend(handles=[Patch(color=BLUE, label="Normal start (31 runs)"),
                        Patch(color=ORANGE, label="Injected parking error (31 runs)")],
               loc="upper center", bbox_to_anchor=(.5, 1.08), ncol=2, handlelength=1)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_door_astar")


def alignment():
    r = [x for x in rows("door_results.csv") if x["table"] == "alignment_50" and x["condition"] == "pooled"]
    order = ["none", "learned handle locator", "oracle handle (face from 1.2-1.5 m)", "oracle approach pose"]
    names = ["No\nalignment", "Learned\nlocator (ours)", "Oracle\nhandle position", "Oracle\napproach pose"]
    sel = [next(v for v in r if v["arm"] == o) for o in order]
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    x = np.arange(len(order))
    val = np.array([int(v["success"]) for v in sel]) / 100 * 100
    lo = np.array([float(v["ci_low"]) * 100 for v in sel])
    hi = np.array([float(v["ci_high"]) * 100 for v in sel])
    bars(ax, x, val, lo, hi, [REF, BLUE, REF, REF], .45)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Door task success (%)")
    grid(ax)
    save(fig, "fig_alignment_success")


def alignment_poses():
    r = rows("alignment_open_poses.csv")
    order = [("none", "No alignment"), ("learned handle locator", "Learned locator (ours)"),
             ("oracle handle (face from 1.2-1.5 m)", "Oracle handle position")]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), sharex=True, sharey=True)
    for ax, (mode, title) in zip(axes, order):
        sub = [v for v in r if v["mode"] == mode and v["split"] == "cal"]
        for ok, face, lab in ((1, BLUE, "Door opened (success)"), (0, "white", "Failed")):
            s = [v for v in sub if int(v["success"]) == ok]
            ax.scatter([np.degrees(float(v["handle_bearing_rad"])) for v in s], [float(v["handle_distance_m"]) for v in s],
                       s=22, facecolor=face, edgecolor=BLUE, linewidth=.9, label=lab, zorder=3)
        ax.axhspan(1.2, 1.5, color=BLUE, alpha=.08, lw=0, zorder=1)
        ax.set_title(title, fontsize=10.5)
        grid(ax, "both")
    axes[0].set_ylabel("Distance to handle (m)")
    axes[1].set_xlabel("Handle bearing from robot heading (deg)")
    axes[0].set_xlim(-150, 150)
    axes[0].set_xticks([-120, -60, 0, 60, 120])
    axes[0].set_ylim(.8, 2.4)
    axes[2].legend(loc="upper right", handletextpad=.2, borderaxespad=0, fontsize=9.5)
    fig.tight_layout(w_pad=.8)
    save(fig, "fig_alignment_poses")


def chain():
    r = rows("chain_results.csv")
    stages = [("door_opened_ever", "Door\nopened"), ("through_door_ever", "Through\ndoor"),
              ("reached_pick_pose_ever", "At pick\npose"), ("picked_ever", "Object\npicked")]
    arms = [("qwen", "Qwen supervisor (ours)", BLUE), ("schedule", "Fixed schedule", ORANGE), ("teacher", "Privileged teacher", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for ax, (cond, title) in zip(axes, (("normal", "Normal start"), ("parking_error", "Injected parking error"))):
        x = np.arange(len(stages))
        for k, (arm, lab, color) in enumerate(arms):
            v = next(q for q in r if q["arm"] == arm and q["condition"] == cond)
            n = int(v["runs"])
            val = np.array([int(v[s]) for s, _ in stages]) / n * 100
            ax.bar(x + (k - 1) * .27, val, .25, color=color, edgecolor="white", linewidth=1)
        ax.set_xticks(x, [s for _, s in stages])
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=10.5)
        grid(ax)
    axes[0].set_ylabel("% of runs reaching stage")
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in arms], loc="upper center", bbox_to_anchor=(.5, 1.08),
               ncol=3, handlelength=1)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_chain_stages")


def chain_reports():
    r = rows("chain_results.csv")
    arms = [("qwen", "Qwen (ours)"), ("schedule", "Fixed schedule"), ("teacher", "Teacher")]
    labels, correct, false, other = [], [], [], []
    for arm, name in arms:
        for cond, cn in (("normal", "normal"), ("parking_error", "parking error")):
            v = next(q for q in r if q["arm"] == arm and q["condition"] == cond)
            n = int(v["runs"])
            labels.append(f"{name}, {cn}")
            correct.append(int(v["correct_report"]) / n * 100)
            false.append(int(v["false_finish"]) / n * 100)
            other.append(100 - correct[-1] - false[-1])
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for val, color, lab in ((correct, BLUE, "Correct report (finish when picked, stop otherwise)"),
                            (false, ORANGE, "False finish"), (other, "#d9d9d9", "No report: budget ran out (1 run: missed finish)")):
        ax.barh(y, val, .55, left=left, color=color, edgecolor="white", linewidth=1.5, label=lab)
        left += np.array(val)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of runs")
    ax.legend(loc="upper center", bbox_to_anchor=(.38, -.25), ncol=1, fontsize=9.5, handlelength=1)
    grid(ax, "x")
    save(fig, "fig_chain_reports")


def pick():
    r = rows("pick_diagnosis.csv")
    order = [("Released training starts (train houses)", "MolmoBot training episodes"),
             ("Official pick benchmark (held-out houses)", "Official benchmark, held-out houses"),
             ("Benchmark target + door-episode start", "Benchmark target + chain start"),
             ("Chain v6 target + benchmark start", "Chain target + benchmark start"),
             ("Chain targets v7 (datagen rules)", "Chain targets, data-generation rules"),
             ("Chain targets v6 (used in the chain)", "Chain targets (used in the chain)")]
    sel = [next(v for v in r if v["condition"] == o) for o, _ in order]
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    y = np.arange(len(order))[::-1]
    val = np.array([float(v["success_rate"]) * 100 for v in sel])
    lo = np.array([float(v["ci_low"]) * 100 for v in sel])
    hi = np.array([float(v["ci_high"]) * 100 for v in sel])
    colors = [TRAIN, REF, REF, BLUE, BLUE, BLUE]
    ax.barh(y, val, .5, color=colors, edgecolor="white", linewidth=1)
    ax.errorbar(val, y, xerr=[val - lo, hi - val], fmt="none", ecolor=INK2, elinewidth=.8, capsize=2, capthick=.8)
    for yi, v, h, s in zip(y, val, hi, sel):
        ax.text(h + 1.5, yi, f"{s['success']}/{s['runs']}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, [n for _, n in order])
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(0, 85)
    ax.legend(handles=[Patch(color=TRAIN, label="Training target"), Patch(color=REF, label="Benchmark target"),
                       Patch(color=BLUE, label="Chain target")],
              loc="lower right", handlelength=1, fontsize=9.5)
    ax.set_xlabel("MolmoBot pick success (%), 400 actions")
    grid(ax, "x")
    save(fig, "fig_pick_diagnosis")


def training():
    r = rows("chain_supervisor_training.csv")
    pts = [(0 if v["checkpoint"] == "base" else int(v["checkpoint"]), float(v["macro_f1"]), float(v["finish_f1"])) for v in r]
    pts.sort()
    fig, ax = plt.subplots(figsize=(4.4, 2.4))
    x = [p[0] for p in pts]
    for i, (lab, color) in enumerate((("Macro F1 (8 decisions)", BLUE), ("Finish F1", ORANGE)), start=1):
        ax.plot(x, [p[i] for p in pts], color=color, lw=2, marker="o", ms=4.5, mec="white", mew=1, label=lab,
                solid_capstyle="round")
    best = max(pts[1:], key=lambda p: p[1])
    ax.scatter([best[0]], [best[1]], s=90, facecolor="none", edgecolor=INK, linewidth=1, zorder=4)
    ax.annotate(f"selected checkpoint ({best[1]:.2f})", (best[0], best[1]), xytext=(-95, -105), textcoords="offset points",
                fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=.7))
    ax.set_xlabel("Optimizer updates (0 = base model)")
    ax.set_ylabel("Calibration score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=9.5, handlelength=1.5)
    grid(ax)
    save(fig, "fig_supervisor_training")


def locator():
    r = rows("locator_curve.csv")
    e = [int(v["epoch"]) for v in r]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.3))
    axes[0].plot(e, [float(v["xy_error_median_m"]) * 100 for v in r], color=BLUE, lw=2, label="median")
    axes[0].plot(e, [float(v["xy_error_p90_m"]) * 100 for v in r], color=ORANGE, lw=2, label="90th percentile")
    axes[0].set_ylabel("Handle position error (cm)")
    axes[0].legend(fontsize=9.5, handlelength=1.5)
    axes[1].plot(e, [float(v["visibility_accuracy"]) * 100 for v in r], color=BLUE, lw=2)
    axes[1].set_ylabel("Visibility accuracy (%)")
    axes[1].set_ylim(80, 100)
    for ax in axes:
        ax.set_xlabel("Epoch")
        grid(ax)
    axes[0].set_ylim(0, 90)
    fig.suptitle("Handle locator on held-out calibration houses", x=.02, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_locator_training")


if __name__ == "__main__":
    for f in (door_astar, alignment, alignment_poses, chain, chain_reports, pick, training, locator):
        f()
