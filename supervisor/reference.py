"""Reference without images: what time, grippers and (optionally) arm joints alone say about the same questions.

Gradient-boosted trees, scored on exactly the evaluation examples of supervisor.train, trained on v1 only and on
v1 + recorded MolmoBot runs with the same mix of example kinds. `text` sees what the supervisor reads as text
(grippers, time, skill history); `joints` also sees the arm joints. The supervisor model must beat both; where it does
not, the images add nothing. CPU only.

    python -m supervisor.reference --output $PART_BASELINE_ROOT/evaluations/supervisor_reference_v1_molmobot
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from supervisor.prompt import ARMS, GRIPPERS, HISTORY, time_text
from supervisor.rows import file_of, load_rows
from supervisor.train import TARGETS, eval_rows, kind, training_rows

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
    parser.add_argument("--eval-per-cell", type=int, default=100)
    args = parser.parse_args()
    rows = {s: load_rows(s) for s in ("v1", "molmobot")}
    held = eval_rows([r for s in rows for r in rows[s] if r["split"] == "calibration"], args.eval_per_cell, 1)
    asked = ("open", "pick")
    train = [r for r in training_rows(rows, rows) if r["skill"] in asked]
    held = [r for r in held if r["skill"] in asked]
    by_file = {}
    for r in train + held:
        by_file.setdefault((r["source"], r["dataset"], r["file"]), []).append(r)
    with ThreadPoolExecutor(8) as pool:
        for group, x in zip(by_file.values(), pool.map(features, by_file.values())):
            for r, v in zip(group, x):
                r["x"] = v
    n = len(GRIPPERS) * len(HISTORY)
    columns = dict(text=[*range(n), -3, -2, -1], joints=slice(None))
    result = {}
    for sources in (("v1",), ("v1", "molmobot")):
        for inputs, use in columns.items():
            said = {}
            for skill in asked:
                fit = [r for r in train if r["source"] in sources and r["skill"] == skill]
                pool_size = Counter((r["source"], kind(r)) for r in train)
                weight = np.array([TARGETS[r["source"]][kind(r)] / pool_size[r["source"], kind(r)] for r in fit])
                model = HistGradientBoostingClassifier(random_state=0, max_iter=300, learning_rate=0.05)
                model.fit(np.stack([r["x"] for r in fit])[:, use], [r["status"] for r in fit], sample_weight=weight / weight.mean())
                mine = [r for r in held if r["skill"] == skill]
                said.update(zip(map(id, mine), model.predict(np.stack([r["x"] for r in mine])[:, use])))
            for source in rows:
                for skill in asked:
                    cell = [r for r in held if r["source"] == source and r["skill"] == skill]
                    recall = {t: round(float(np.mean([said[id(r)] == t for r in cell if r["status"] == t])), 3)
                              for t in sorted({r["status"] for r in cell})}
                    key = f"train {'+'.join(sources)} | {inputs} | test {source} {skill}"
                    result[key] = dict(examples=dict(Counter(r["status"] for r in cell)), recall=recall,
                                       mean_recall=round(float(np.mean(list(recall.values()))), 3),
                                       false_success=round(float(np.mean([said[id(r)] == "succeeded" for r in cell
                                                                          if r["status"] != "succeeded"])), 3))
                    print(key, json.dumps(result[key]), flush=True)
    Path(args.output).mkdir(parents=True, exist_ok=False)
    (Path(args.output) / "summary.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
