"""Rebuild an evaluated episode's scene once and save it as a standalone MuJoCo model (.mjb)."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path, required=True, help="evaluation output folder with receipt.json")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    import mujoco
    from navigation_opening.missions import load
    from navigation_opening.native import load_native_task
    receipt = json.loads((a.episode / "receipt.json").read_text())
    case, episode_path = load(Path(receipt["case_path"]))
    physics = np.load(a.episode / "privileged/physics.npz")
    a.output.mkdir(parents=True, exist_ok=True)
    sampler, sim, _ = load_native_task(case, episode_path, a.output / "native_logs", 2)
    try:
        model = sim.env.mj_model
        if model.nq != physics["qpos"].shape[1]:
            raise ValueError(f"State size differs: model {model.nq}, recorded {physics['qpos'].shape[1]}")
        mujoco.mj_saveModel(model, str(a.output / "scene.mjb"), None)
        data = mujoco.MjData(model)
        truth = [json.loads(l) for l in (a.episode / "privileged/truth.jsonl").read_text().splitlines()]
        data.qpos[:] = physics["qpos"][0]
        mujoco.mj_forward(model, data)
        meta = dict(episode=str(a.episode.resolve()), case_path=receipt["case_path"], house=receipt["house"],
                    target=case["target"], nq=int(model.nq), steps=int(physics["qpos"].shape[0]),
                    truth_rows=len(truth))
        (a.output / "scene.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta))
    finally:
        sampler.close()


if __name__ == "__main__":
    main()
