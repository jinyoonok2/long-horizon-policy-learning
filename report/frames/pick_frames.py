"""Pick attempts at chain targets, seen from the robot head camera (frames of the recorded head_camera.mp4 of
pick_v7_20261204 runs; the video keeps every second action). Frames are shown as recorded, side by side, all cropped to the same
central window (rows 10-85 %, columns 15-85 %) so the table and gripper are larger.
Rows: one success and one failure with the same object type (bowl) for comparison.

    $PART_PYTHON pick_frames.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = Path("/bigtemp/xna8aw/part-aware-policy-learning/artifacts/evaluations/long_horizon_chain/pick_v7_20261204/runs")
SHOTS = [("v6", "train_146"), ("v6", "train_242")]  # bowl: success at action 137 / failure after 400 actions


def main():
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(SHOTS), 3, figsize=(6.6, 1.42 * len(SHOTS)))
    log = []
    for row, (arm, case) in zip(axes, SHOTS):
        run = RUNS / arm / case
        result = json.loads((run / "result.json").read_text())
        frames = imageio.mimread(run / "head_camera.mp4", memtest=False)
        last = len(frames) - 1
        idx = [0, last // 2, last]
        for ax, i in zip(row, idx):
            h, w = frames[i].shape[:2]
            ax.imshow(frames[i][int(.10 * h):int(.85 * h), int(.15 * w):int(.85 * w)])
            ax.set_axis_off()
        log.append(dict(run=str(run), object=result["chain"]["object_words"], success=result["success"],
                        steps=result["steps"], frames=len(frames), shown_frames=idx, shown_actions=[2 * i for i in idx]))
    fig.subplots_adjust(wspace=.03, hspace=.05, left=0, right=1, top=1, bottom=0)
    fig.savefig(HERE / "fig_pick_examples.pdf", bbox_inches="tight", pad_inches=.02)
    fig.savefig(HERE / "fig_pick_examples.png", dpi=200, bbox_inches="tight", pad_inches=.02)
    (HERE / "fig_pick_examples.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
