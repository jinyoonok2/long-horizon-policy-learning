"""Arrange the six third-person stills of one Qwen-supervised chain episode (chain_stills/, rendered by
render_stills.py from eval_chain_20261201/runs/train_052_qwen_offset_s0) into one figure. Only panel letters are
added; the stills themselves are unmodified simulator renders.

Episode (parking-error start, Qwen supervisor): (a) navigation ends at the injected wrong pose; (b) MolmoBot's opening
attempt misses the handle; (c) Qwen chose recover: the scripted retreat backs up 0.45 m with arms home; (d) after
re-navigating, the second opening pushes the door open; (e) traverse through the doorway; (f) MolmoBot pick lifts
the remote control 22 cm. At the end Qwen answered stop instead of finish (the single missed finish of Table X).

    $PART_PYTHON compose_chain.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["s1_navigate_parking_error", "s2_open_fails", "s3_recover", "s4_door_opened", "s5_traverse", "s6_pick_lifted"]


def main():
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Nimbus Sans"})
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 2.9))
    for ax, name, letter in zip(axes.ravel(), NAMES, "abcdef"):
        ax.imshow(imageio.imread(HERE / "chain_stills" / f"{name}.png"))
        ax.text(.025, .955, letter, transform=ax.transAxes, ha="left", va="top", fontsize=11, fontweight="bold",
                color="#191919", bbox=dict(boxstyle="round,pad=.25", facecolor="white", edgecolor="none"))
        ax.set_axis_off()
    fig.subplots_adjust(wspace=.025, hspace=.04, left=0, right=1, top=1, bottom=0)
    fig.savefig(HERE / "fig_chain_episode.pdf", bbox_inches="tight", pad_inches=.02, dpi=300)
    fig.savefig(HERE / "fig_chain_episode.png", bbox_inches="tight", pad_inches=.02, dpi=220)
    shots = json.loads((HERE / "chain_stills/shots_rendered.json").read_text())
    print(json.dumps([dict(name=s["name"], row=s["row"], skill=s["skill"]) for s in shots["shots"]]))


if __name__ == "__main__":
    main()
