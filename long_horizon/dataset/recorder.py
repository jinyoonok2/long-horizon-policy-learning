"""Episode recording with public inputs and privileged truth kept apart.

inputs/      what a supervisor may see: JPEG frames, joints, query packets
privileged/  simulator truth per action, for labels and scoring only
"""
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from ..core.packet import JOINTS


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


class EpisodeRecorder:
    def __init__(self, folder, *, quality=90):
        self.folder, self.quality = Path(folder), quality
        (self.folder / "inputs/images").mkdir(parents=True)
        (self.folder / "privileged").mkdir()
        self.queries = (self.folder / "inputs/queries.jsonl").open("x")
        self.events = (self.folder / "events.jsonl").open("x")
        self.truth = (self.folder / "privileged/truth.jsonl").open("x")
        self.physics = []
        self.saved = {}

    def _image(self, action_count, name, pixels):
        relative = f"images/{action_count:06d}_{name}.jpg"
        if relative not in self.saved:
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format="JPEG", quality=self.quality, subsampling=0)
            (self.folder / "inputs" / relative).write_bytes(buffer.getvalue())
            self.saved[relative] = True
        return relative

    def query(self, packet, meta):
        stored = dict(packet, observation_history=[
            dict(age_actions=f["age_actions"],
                 joints={k: plain(np.asarray(f["joints"][k])) for k in JOINTS},
                 cameras={n: self._image(meta["action_count"] - f["age_actions"], n, v)
                          for n, v in f["cameras"].items()})
            for f in packet["observation_history"]])
        self._line(self.queries, dict(meta=meta, packet=stored))

    def event(self, value):
        self._line(self.events, value)

    def state(self, action_count, skill, truth, physics):
        self._line(self.truth, dict(plain(truth), action_count=action_count, skill=skill))
        self.physics.append(physics)

    @staticmethod
    def _line(stream, value):
        stream.write(json.dumps(plain(value), allow_nan=False) + "\n")
        stream.flush()

    def close(self):
        for stream in (self.queries, self.events, self.truth):
            stream.close()
        if self.physics:
            # Full states allow later matched RGB-D rendering for NavDP.
            np.savez_compressed(self.folder / "privileged/physics.npz",
                                time=np.array([p[0] for p in self.physics]),
                                qpos=np.array([p[1] for p in self.physics]),
                                qvel=np.array([p[2] for p in self.physics]))
