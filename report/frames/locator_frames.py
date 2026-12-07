"""Handle-locator examples on recorded NavDP head-camera frames (224 px RGB-D renders from the handle-locator data,
held-out calibration houses; one random frame per house, the k-th example drawn from frames whose true handle
lies in the k-th horizontal quarter of the image). Each frame is shown as rendered; only markers are added: a ring at the true handle
pixel (from the simulator label) and a cross at the locator's estimate. The locator predicts the handle's base-frame
(x, y); the cross is that point at the true handle height, projected with a pinhole model fitted per house to the
labelled (handle position -> pixel) pairs of that house (the head camera is fixed within a house).

    $PART_PYTHON locator_frames.py      (CPU is enough)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A = Path("/bigtemp/xna8aw/part-aware-policy-learning/artifacts/alignment")
DATA, WEIGHTS = A / "handle_data_20261202/calibration", A / "locator_20261202/locator.pt"
SIZE, FOV = 224, 138.34353348413956


def rot(r):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(r).as_matrix()


def project(params, pts):
    """Pinhole camera at params[:3] (base frame) with orientation rotvec params[3:]; x forward, y left, z up."""
    R = rot(params[3:])
    d = (np.asarray(pts) - params[:3]) @ R  # camera frame: [forward, left, up]
    f = SIZE / 2 / np.tan(np.radians(FOV) / 2)
    return np.stack([SIZE / 2 - f * d[:, 1] / d[:, 0], SIZE / 2 - f * d[:, 2] / d[:, 0]], 1)


def fit(rows):
    from scipy.optimize import least_squares
    pts = np.array([r["handle_base"] for r in rows])
    pix = np.array([r["pixel"] for r in rows])
    res = least_squares(lambda p: (project(p, pts) - pix).ravel(), np.r_[0.1, 0., 1.4, 0., .5, 0.])
    return res.x, float(np.median(np.linalg.norm(project(res.x, pts) - pix, axis=1)))


def main():
    import imageio.v2 as imageio
    from long_horizon.alignment.locator import HandleLocator
    loc = HandleLocator(WEIGHTS, device="cpu")
    rng = np.random.default_rng(20261204)
    houses = sorted(p.parent for p in DATA.glob("*/labels.json"))
    picked, log = [], []
    for house in rng.permutation(houses):
        meta = json.loads((house / "labels.json").read_text())
        frames = np.load(house / "frames.npz")
        vis = [i for i, r in enumerate(meta["rows"]) if r["visible"]]
        if len(vis) < 12:
            continue
        params, resid = fit([meta["rows"][i] for i in vis])
        if resid > 2.:
            continue
        # one frame per horizontal quarter of the image (by the true handle pixel), so examples span the view
        k = len(picked)
        band = [j for j in vis if k * SIZE / 4 <= meta["rows"][j]["pixel"][0] < (k + 1) * SIZE / 4]
        if not band:
            continue
        i = int(rng.choice(band))
        row = meta["rows"][i]
        xy, p = loc(frames["rgb"][i], frames["depth"][i])
        est = project(params, [[xy[0], xy[1], row["handle_base"][2]]])[0]
        err = float(np.linalg.norm(np.asarray(xy) - np.asarray(row["handle_base"][:2])))
        picked.append((house.name, frames["rgb"][i], np.asarray(row["pixel"]), est))
        log.append(dict(house=house.name, frame=i, error_m=round(err, 3), p_visible=round(p, 3), fit_residual_px=round(resid, 2),
                        handle_distance_m=round(row["handle_distance_m"], 2)))
        if len(picked) == 4:
            break
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.85))
    for ax, (name, rgb, true, est) in zip(axes, picked):
        ax.imshow(rgb)
        ax.scatter([true[0]], [true[1]], s=320, facecolor="none", edgecolor="white", linewidth=1.8)
        ax.scatter([est[0]], [est[1]], s=55, marker="x", color="#f47230", linewidth=1.8)
        ax.set_axis_off()
    fig.subplots_adjust(wspace=.04, left=0, right=1, top=1, bottom=0)
    fig.savefig(HERE / "fig_locator_examples.pdf", bbox_inches="tight", pad_inches=.02)
    fig.savefig(HERE / "fig_locator_examples.png", dpi=220, bbox_inches="tight", pad_inches=.02)
    (HERE / "fig_locator_examples.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
