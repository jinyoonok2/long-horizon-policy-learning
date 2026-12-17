"""Reads supervisor examples: `v1` (dataset v1, supervisor.export) or `molmobot` (recorded MolmoBot runs,
supervisor.molmobot). Both have the same columns and files."""
import io
import json
import os
from pathlib import Path

import numpy as np

from supervisor import prompt

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
FOLDERS = dict(v1=STORE / "prepared/supervisor", molmobot=STORE / "prepared/supervisor_molmobot")


def load_rows(source: str = "v1") -> list[dict]:
    """Every example except the start of an episode (always `navigate`, never asked)."""
    rows = []
    for path in sorted(FOLDERS[source].glob("*/rows_p*.jsonl")):
        rows += [dict(json.loads(line), source=source) for line in path.open()]
    return [r for r in rows if r["skill"] != "idle"]


def file_of(row: dict) -> Path:
    return FOLDERS[row["source"]] / row["dataset"] / row["file"]


def answer_of(row: dict) -> str:
    door = row["door_direction"] if row["skill"] in prompt.DOOR_SKILLS else None
    line = prompt.answer(row["status"], row["reason"], row["command"], door)
    if line not in prompt.answers(row["skill"]):
        raise ValueError(f"not a valid answer for {row['skill']}: {line}")
    return line


def messages_of(row: dict) -> list[dict]:
    import h5py
    from PIL import Image
    with h5py.File(file_of(row), "r") as f:
        at = {int(s): i for i, s in enumerate(f["steps"][:])}
        wrist = int(np.flatnonzero(f["wrist_steps"][:] == row["step"])[0])

        def image(camera, index):
            return Image.open(io.BytesIO(f[camera][index].tobytes())).convert("RGB")

        moments = [dict(age=row["step"] - s, image=image("head_camera", at[s]),
                        joints={k: f[f"joints/{k}"][at[s]] for k in prompt.GRIPPERS})
                   for s in row["history"]]
        wrists = {name: image(name, wrist) for name in prompt.WRISTS}
    return prompt.messages(row["instruction"], row["skill"], row["skill_steps"], row["previous_skills"], row["report"],
                           moments, wrists)
