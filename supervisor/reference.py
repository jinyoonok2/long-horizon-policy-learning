"""Reference without images: what joints, time and the skill history alone say about the same questions.

Gradient-boosted trees on the supervisor examples (train houses -> calibration houses), one per skill and question:
pick (running / finish / failed), open (running / opened / failed) and push or pull at the door. The supervisor model
must beat this on the same rows; where it does not, the images add nothing. CPU only.

    python -m supervisor.reference --output $PART_BASELINE_ROOT/evaluations/supervisor_reference_v1
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from supervisor.prompt import ARMS, GRIPPERS, HISTORY, time_text
from supervisor.rows import file_of, load_rows

TIMES = ("under 5 s", "5-15 s", "15-30 s", "30-60 s", "over 60 s")


def features(rows: list[dict]) -> np.ndarray:
    """One chain file's rows: grippers at the four moments, arms now, arm motion since each moment, time, history."""
    import h5py
    with h5py.File(file_of(rows[0]), "r") as f:
        at = {int(s): i for i, s in enumerate(f["steps"][:])}
        joints = {k: f[f"joints/{k}"][:] for k in (*ARMS, *GRIPPERS)}
    out = []
    for r in rows:
        index = [at[max(r["step"] - h, min(r["history"]))] for h in HISTORY]
        now = index[-1]
        x = [abs(float(joints[g][i, 0])) for g in GRIPPERS for i in index]
        x += [float(v) for a in ARMS for v in joints[a][now]]
        x += [float(np.abs(joints[a][now] - joints[a][i]).sum()) for a in ARMS for i in index[:-1]]
        x += [TIMES.index(time_text(r["skill_steps"])), Counter(r["previous_skills"])["recover"], len(r["previous_skills"])]
        out.append(x)
    return np.array(out, dtype=np.float32)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [r for r in load_rows() if r["skill"] in ("open", "pick", "approach_door")]
    by_file = {}
    for r in rows:
        by_file.setdefault((r["dataset"], r["file"]), []).append(r)
    groups = list(by_file.values())
    with ThreadPoolExecutor(8) as pool:
        x = np.concatenate(list(pool.map(features, groups)))
    rows = [r for g in groups for r in g]
    train = np.array([r["split"] == "train" for r in rows])
    result = {}
    for name, skill, target in (("pick", ("pick",), "status"), ("open", ("open",), "status"),
                                ("door_direction", ("open", "approach_door"), "door_direction")):
        use = np.array([r["skill"] in skill and r[target] is not None for r in rows])
        y = np.array([str(r[target]) for r in rows])
        model = HistGradientBoostingClassifier(class_weight="balanced", random_state=0, max_iter=300, learning_rate=0.05)
        model.fit(x[use & train], y[use & train])
        truth, guess = y[use & ~train], model.predict(x[use & ~train])
        recall = {c: round(float((guess[truth == c] == c).mean()), 3) for c in model.classes_}
        precision = {c: round(float((truth[guess == c] == c).mean()), 3) if (guess == c).any() else None
                     for c in model.classes_}
        result[name] = dict(train=int((use & train).sum()), calibration=int(len(truth)), support=dict(Counter(truth.tolist())),
                            recall=recall, precision=precision, mean_recall=round(float(np.mean(list(recall.values()))), 3))
        print(name, json.dumps(result[name]), flush=True)
    Path(args.output).mkdir(parents=True, exist_ok=False)
    (Path(args.output) / "summary.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
