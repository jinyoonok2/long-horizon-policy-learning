"""Lossless observations, applied actions and simulator state for real rollouts."""

import io
import json
from pathlib import Path
from urllib.parse import quote

import h5py
import numpy as np
from PIL import Image


def write_value(parent, key, value):
    name = quote(str(key), safe="")
    if isinstance(value, dict):
        node = parent.create_group(name)
        node.attrs["kind"] = "mapping"
        for child, item in value.items():
            write_value(node, child, item)
    elif isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == 3 and value.shape[-1] in (3, 4):
        buffer = io.BytesIO()
        Image.fromarray(value).save(buffer, format="PNG", compress_level=1)
        node = parent.create_dataset(name, data=np.frombuffer(buffer.getvalue(), dtype=np.uint8))
        node.attrs["kind"] = "png"
        node.attrs["shape"] = value.shape
    elif value is None or isinstance(value, str):
        node = parent.create_dataset(name, data=json.dumps(value), dtype=h5py.string_dtype("utf-8"))
        node.attrs["kind"] = "json"
    else:
        array = np.asarray(value)
        if array.dtype.kind in "biufc":
            node = parent.create_dataset(name, data=array, compression="lzf" if array.ndim and array.size else None)
            node.attrs["kind"] = "array"
        elif isinstance(value, (list, tuple)):
            node = parent.create_group(name)
            node.attrs["kind"] = "sequence"
            for index, item in enumerate(value):
                write_value(node, str(index), item)
        else:
            raise TypeError(f"Unsupported observation type at {key}: {type(value).__name__}")
    node.attrs["original_key"] = str(key)


class TrajectoryRecorder:
    """One pre-action observation plus one post-observation per applied action.

    PNG preserves camera pixels exactly. Inputs and privileged scoring/physics
    are separate groups. Partial files remain readable after execution errors.
    """
    def __init__(self, path, metadata):
        self.path = Path(path)
        self.file = h5py.File(self.path, "x")
        self.file.attrs.update(schema_version=1, complete=False, observations=0, transitions=0,
                               metadata_json=json.dumps(metadata), image_codec="lossless_png")
        self.observations = self.file.create_group("observations")
        self.transitions = self.file.create_group("transitions")
        self.count = 0

    def observation(self, observation, task, score):
        index = len(self.observations)
        node = self.observations.create_group(f"{index:06d}")
        write_value(node, "inputs", observation)
        data = task.env.mj_datas[0]
        write_value(node, "physics", dict(time=float(data.time), qpos=data.qpos.copy(),
                    qvel=data.qvel.copy(), ctrl=data.ctrl.copy()))
        write_value(node, "scoring", score)
        self.file.attrs["observations"] = len(self.observations)
        self.file.flush()
        if index == 0 or index % 10 == 0:
            path = self.path.parent/"progress.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(state="recording", observations=len(self.observations),
                                            transitions=self.count, sim_time=float(data.time)))+"\n")
            temp.replace(path)

    def transition(self, action, skill, reward, terminated, truncated, info, observation, task, score, *, stage_id=None):
        if len(self.observations) != self.count + 1:
            raise RuntimeError("Trajectory observation/action alignment lost")
        node = self.transitions.create_group(f"{self.count:06d}")
        node.attrs.update(skill=skill, from_observation=self.count, to_observation=self.count+1)
        if stage_id is not None:
            node.attrs["stage_id"] = stage_id
        for key, value in dict(action=action, reward=reward, terminated=terminated, truncated=truncated, info=info).items():
            write_value(node, key, value)
        self.count += 1
        self.file.attrs["transitions"] = self.count
        self.observation(observation, task, score)

    def close(self, *, result=None, error=None):
        if not self.file:
            return
        self.file.attrs["complete"] = error is None and result is not None
        self.file.attrs["outcome_json"] = json.dumps(result if error is None else dict(error=error))
        self.file.flush()
        self.file.close()
