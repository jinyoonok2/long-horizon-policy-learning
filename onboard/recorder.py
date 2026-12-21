"""What is kept of an evaluation episode: three small videos and the robot's own signals per step.

MolmoSpaces keeps every full-size image in memory until the episode ends (23-41 GB per episode on December 13), which would
limit how many episodes run at once. Here each frame goes straight to H.264 (640 x 360, 10 frames per second, the size of
the supervisor's training images or larger) and the simulator's copy is dropped (`rollout.run_episode`).

    <name>_head_camera.mp4, <name>_wrist_camera_l.mp4, <name>_wrist_camera_r.mp4, <name>_signals.npz
"""
from pathlib import Path

import numpy as np

CAMERAS = ("head_camera", "wrist_camera_l", "wrist_camera_r")
JOINTS = ("torso", "head", "left_arm", "right_arm", "left_gripper", "right_gripper")
SIZE = (640, 360)


class Recorder:
    def __init__(self, folder: Path, name: str, fps: float = 10.0):
        import imageio_ffmpeg
        folder.mkdir(parents=True, exist_ok=True)
        self.path, self.writers, self.signals, self.skills = folder / name, {}, {}, []
        for camera in CAMERAS:
            writer = imageio_ffmpeg.write_frames(f"{self.path}_{camera}.mp4", SIZE, fps=fps, codec="libx264", quality=None,
                                                 macro_block_size=1, output_params=["-crf", "23", "-preset", "veryfast",
                                                                                    "-threads", "1"])
            writer.send(None)
            self.writers[camera] = writer

    def add(self, observation, skill: str):
        """One observation; `skill` is the skill that led to it ("start" for the first)."""
        import cv2
        for camera, writer in self.writers.items():
            writer.send(np.ascontiguousarray(cv2.resize(observation[camera], SIZE, interpolation=cv2.INTER_AREA)))
        self.skills.append(skill)
        for joint in JOINTS:
            if joint in observation["qpos"]:
                self.signals.setdefault(joint, []).append(np.asarray(observation["qpos"][joint], np.float32))
        self.signals.setdefault("pose_estimate", []).append(np.asarray(observation["pose_estimate"], np.float32))

    def close(self):
        for writer in self.writers.values():
            writer.close()
        np.savez_compressed(f"{self.path}_signals.npz", skill=np.array(self.skills),
                            **{k: np.stack(v) for k, v in self.signals.items()})
