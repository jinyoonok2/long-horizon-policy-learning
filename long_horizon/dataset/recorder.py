"""Episode recording with public inputs and privileged truth kept apart.

inputs/      what a supervisor may see: JPEG frames, joints, query packets
privileged/  simulator truth per action, for labels and scoring only
steps/       every action for training other skills: commands, sensors, camera video
"""
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from ..core.packet import CAMERAS, JOINTS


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


def leaves(value, prefix=""):
    """Numeric, non-image observation entries as flat name -> array."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, f"{prefix}{str(key).replace('/', '.')}.")
        return
    try:
        array = np.asarray(value)
    except ValueError:
        return
    if array.dtype.kind in "biuf" and not (array.dtype == np.uint8 and array.ndim == 3):
        yield prefix[:-1], array


class Video:
    def __init__(self, path, shape, fps=10, crf=18):
        import av
        self.av = av
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=fps, options=dict(crf=str(crf), preset="veryfast", g="10"))
        self.stream.height, self.stream.width = shape[:2]
        self.stream.pix_fmt = "yuv420p"

    def add(self, pixels):
        for packet in self.stream.encode(self.av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


class EpisodeRecorder:
    def __init__(self, folder, *, quality=90):
        self.folder, self.quality = Path(folder), quality
        (self.folder / "inputs/images").mkdir(parents=True)
        (self.folder / "privileged").mkdir()
        self.queries = (self.folder / "inputs/queries.jsonl").open("x")
        self.events = (self.folder / "events.jsonl").open("x")
        self.truth = (self.folder / "privileged/truth.jsonl").open("x")
        (self.folder / "steps").mkdir()
        self.actions = (self.folder / "steps/actions.jsonl").open("x")
        self.sensors, self.sensor_steps, self.videos = {}, 0, {}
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

    def command(self, action_count, skill, action):
        """The command sent at `action_count`; it produces observation action_count + 1."""
        self._line(self.actions, dict(action_count=action_count, skill=skill, command=action))

    def observe(self, observation, ctrl):
        """Observation index equals the action count: index 0 precedes any action."""
        for name, array in leaves(dict(observation, ctrl=ctrl)):
            self.sensors.setdefault(name, []).append((self.sensor_steps, array.copy()))
        for name in CAMERAS:
            if name in observation:
                if name not in self.videos:
                    self.videos[name] = Video(self.folder / f"steps/{name}.mp4", observation[name].shape)
                self.videos[name].add(observation[name])
        self.sensor_steps += 1

    def state(self, action_count, skill, truth, physics):
        self._line(self.truth, dict(plain(truth), action_count=action_count, skill=skill))
        self.physics.append(physics)

    @staticmethod
    def _line(stream, value):
        stream.write(json.dumps(plain(value), allow_nan=False) + "\n")
        stream.flush()

    def close(self):
        for stream in (self.queries, self.events, self.truth, self.actions):
            stream.close()
        for video in self.videos.values():
            video.close()
        self._save_sensors()
        if self.physics:
            # Full states allow later matched RGB-D rendering for NavDP.
            np.savez_compressed(self.folder / "privileged/physics.npz",
                                time=np.array([p[0] for p in self.physics]),
                                qpos=np.array([p[1] for p in self.physics]),
                                qvel=np.array([p[2] for p in self.physics]))

    def _save_sensors(self):
        if not self.sensors:
            return
        import h5py
        with h5py.File(self.folder / "steps/sensors.h5", "x") as out:
            out.attrs["steps"] = self.sensor_steps
            for name, entries in self.sensors.items():
                group = out.create_group(name)
                # Entries that change shape or go missing stay aligned through `index`.
                shapes = sorted({a.shape for _, a in entries})
                for n, shape in enumerate(shapes):
                    chosen = [(i, a) for i, a in entries if a.shape == shape]
                    group.create_dataset(f"value_{n}", data=np.stack([a for _, a in chosen]),
                                         compression="gzip", compression_opts=4)
                    group.create_dataset(f"index_{n}", data=np.array([i for i, _ in chosen]))
