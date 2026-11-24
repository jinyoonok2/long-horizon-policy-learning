"""Read recorded commands and reference states; never set live simulator state."""

import base64
from dataclasses import dataclass, field
import io
import json
from pathlib import Path

import h5py
import numpy as np

from ..missions import digest
from ..source_episodes import ConfigReader, plain


def decode(value):
    raw = (value if isinstance(value, bytes) else value.tobytes()).decode().rstrip("\0")
    return json.loads(raw) if raw else {}


def command_frames(actions):
    """Frame zero is padding; command[k] produces recorded observation[k]."""
    if not actions or actions[0] != {}:
        raise ValueError("Expected empty source command at frame zero")
    frames = []
    for index, command in enumerate(actions[1:], 1):
        if not isinstance(command, dict):
            raise ValueError("Recorded commands must be mappings")
        if command.get("done", False):
            break
        if any(not np.isfinite(np.asarray(value, dtype=float)).all() for value in command.values()):
            raise ValueError("Nonfinite source command")
        frames.append((index, command))
    if not frames:
        raise ValueError("No replayable recorded commands")
    return frames


@dataclass
class Demonstration:
    row: dict
    scene: dict
    config: dict
    initial_qpos: dict
    initial_base: list
    initial_door: dict
    commands: list
    first_success_frame: int
    command_provenance: dict = field(default_factory=lambda:dict(profile="original_partial_commands"))


def read(row, *, preserve_recorded_holds=False):
    path = Path(row["dataset_root"])/row["h5"]
    if digest(path) != row["h5_sha256"]:
        raise ValueError("Source HDF5 changed")
    with h5py.File(path, "r") as saved:
        group = saved[row["trajectory"]]
        scene = decode(group["obs_scene"][()])
        if scene["policy_dt_ms"] != 100.:
            raise ValueError("Pilot supports native 100-ms source commands without resampling")
        config = plain(ConfigReader(io.BytesIO(base64.b64decode(scene["frozen_config"]))).load())
        if config["task_cls_str"].split(".")[-1] != "DoorOpeningTask" or config["robot_config"]["name"] != "rby1m":
            raise ValueError("Expected an RB-Y1 door-opening source")
        success = np.flatnonzero(np.asarray(group["success"], dtype=bool))
        if not len(success) or row.get("valid_trajectory_mask") is not True:
            raise ValueError("Source is not a valid recorded-success demonstration")
        commands = command_frames([decode(x) for x in group["actions/commanded_action"]])
        provenance=dict(profile="original_partial_commands")
        if preserve_recorded_holds:
            from .recorded_holds import restore_holds
            commands, provenance = restore_holds(commands, [decode(x) for x in group["actions/joint_pos"]])
        return Demonstration(row, scene, config, decode(group["obs/agent/qpos"][0]),
            group["obs/extra/robot_base_pose"][0].tolist(),
            decode(group["obs/extra/door_state"][0]), commands, int(success[0]), provenance)
