"""Shared v2 prompt for model-controlled continuation and termination."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .contracts import Command
from .observations import CAMERAS, JOINTS

SYSTEM = (
    "You supervise a mobile robot that must navigate to a specified door and open it. "
    "Inspect the RGB history, observed joints, task and previously issued commands. "
    "The current_skill field says which executor you commanded; it does not say that it succeeded. "
    "You are asked at a fixed action cadence, not because arrival or opening success was detected. "
    "Choose navigate to begin navigation, continue to keep executing the current skill, open when "
    "the robot is ready to begin manipulating the target door, finish only when the requested "
    "opening is visibly complete, or stop if unable to proceed. "
    "Do not infer completion merely from elapsed time or a prior command. "
    "The initial task order is navigation followed by opening. Return only JSON with one key, command."
)
SCHEMA = dict(type="object", properties={"command":{"type":"string", "enum":[x.value for x in Command]}},
              required=["command"], additionalProperties=False)


def messages(packet, *, root=None, wire=False, image_max_side=640):
    # Rebuild the whitelist even if an external caller supplies extra fields.
    text = {k:packet[k] for k in ("instruction", "target_description", "current_skill", "action_count", "skill_action_count")}
    text["recent_commands"] = [{k:c[k] for k in ("command", "action_count")} for c in packet["recent_commands"]]
    content = [dict(type="text", text=json.dumps(text, allow_nan=False))]
    frames = packet["observation_history"]
    if not 1 <= len(frames) <= 3:
        raise ValueError("Expected one to three selected history frames")
    indices = [f["action_count"] for f in frames]
    if (any(type(i) is not int or i<0 for i in indices)
            or indices != sorted(set(indices)) or indices[-1] != packet["action_count"]):
        raise ValueError("History must be chronological and end at the current observation")
    for i, frame in enumerate(frames):
        joints = {name:np.asarray(frame["joints"][name], dtype=float).tolist() for name in JOINTS}
        content.append(dict(type="text", text=json.dumps(dict(action_count=frame["action_count"], joints=joints), allow_nan=False)))
        for name in (CAMERAS if i == len(frames)-1 else CAMERAS[:1]):
            value = frame["cameras"][name]
            if isinstance(value, str):
                if root is None:
                    raise ValueError("A dataset root is required for image files")
                path = (Path(root)/value).resolve()
                if not path.is_relative_to(Path(root).resolve()):
                    raise ValueError("Image outside dataset")
                with Image.open(path) as source:
                    image = source.convert("RGB")
            else:
                image = Image.fromarray(np.asarray(value, dtype=np.uint8)).convert("RGB")
            image.thumbnail((image_max_side,image_max_side), Image.Resampling.LANCZOS)
            content.append(dict(type="text", text=f"{name}, action {frame['action_count']}"))
            if wire:
                buffer = io.BytesIO(); image.save(buffer, format="PNG")
                url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
                content.append(dict(type="image_url", image_url=dict(url=url)))
            else:
                content.append(dict(type="image", image=image))
    return [dict(role="system", content=SYSTEM), dict(role="user", content=content)]
