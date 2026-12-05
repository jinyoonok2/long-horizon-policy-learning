"""Prompt shared by training and serving, generated from the task declaration."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from ..core.packet import validate


def system(task):
    skills = " ".join(f"{s.name}: {s.description}." for s in task.skills)
    return (task.instructions + " Skills: " + skills + " Commands: choose a skill name to start it, "
            "continue to keep the current skill running, finish only when the requested result is visibly "
            "complete, or stop if the task cannot proceed. Do not infer completion from elapsed time alone. "
            "Return only JSON with one key, command.")


def messages(packet, task, *, root=None, wire=False, image_max_side=448):
    validate(packet, task)
    keys = ("instruction", "target_description", "current_skill", "time_in_skill", "previous_skills")
    content = [dict(type="text", text=json.dumps({k: packet[k] for k in keys}, allow_nan=False))]
    for frame in packet["observation_history"]:
        joints = {k: np.round(np.asarray(v, dtype=float), 3).tolist() for k, v in frame["joints"].items()}
        content.append(dict(type="text", text=json.dumps(dict(seconds_ago=frame["age_actions"] / 10, joints=joints))))
        for name, value in frame["cameras"].items():
            if isinstance(value, str):
                if root is None:
                    raise ValueError("A dataset root is required for image files")
                # Relative paths only, without "..": a dataset root may link to image folders (nav_open_pick mixes
                # the door dataset and the chain episodes through two links), so symlinks are not resolved here.
                relative = Path(value)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Image outside dataset")
                path = Path(root) / relative
                with Image.open(path) as source:
                    image = source.convert("RGB")
            else:
                image = Image.fromarray(np.asarray(value, dtype=np.uint8)).convert("RGB")
            image.thumbnail((image_max_side, image_max_side), Image.Resampling.LANCZOS)
            content.append(dict(type="text", text=name))
            if wire:
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
                content.append(dict(type="image_url", image_url=dict(url=url)))
            else:
                content.append(dict(type="image", image=image))
    return [dict(role="system", content=system(task)), dict(role="user", content=content)]
