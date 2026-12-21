"""NavDP as the local driver: from the head depth camera's RGB-D and a sub-goal to a short path (`Navigate(local=...)`).

The model is the public NavDP network with the layers we fine-tuned (`navdp.train`). Input as in training
(`navdp.inputs`): 8 RGB frames 5 steps apart, the current depth, the sub-goal in the robot's frame. Of 16 sampled paths
the mean is used: on held-out houses it was closer to the expert's path (7.2 cm) than the one NavDP's own critic ranks
first (9.8 cm) and than a straight line (7.7 cm).

Known difference to training: the recorded expert drives up to 0.3 m per step, this robot 0.05 m, so its 8 frames cover
a shorter stretch of the way.
"""
from collections import deque
from pathlib import Path

import numpy as np

from navdp import inputs
from onboard.perception import DEPTH_CAMERA

MEMORY, STRIDE, SAMPLES, HORIZON = 8, 5, 16, 24  # navdp.export


class NavDPDriver:
    name = "navdp"

    def __init__(self, model_root: str, layers: str, device: str = "cuda", seed: int = 0):
        import torch
        from navigation_opening.navdp_training.model import load
        self.torch, self.device = torch, device
        self.model, _ = load(Path(model_root), device)
        trained = torch.load(layers, map_location="cpu", weights_only=True)
        missing, unexpected = self.model.load_state_dict(trained, strict=False)
        if unexpected or not trained:
            raise RuntimeError(f"not NavDP layers: {unexpected[:3]}")
        self.model.eval()
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.frames, self.calls = deque(maxlen=(MEMORY - 1) * STRIDE + 1), 0

    def reset(self):
        self.frames.clear()

    def observe(self, obs):
        """Every control step: keep the RGB history."""
        self.frames.append(inputs.square(np.asarray(obs[DEPTH_CAMERA])))

    def path(self, obs, goal_xy) -> np.ndarray:
        """(24, 2) waypoints about 0.2 m apart in the robot's frame toward a sub-goal in front of it."""
        torch = self.torch
        blank = np.zeros((inputs.SIZE, inputs.SIZE, 3), np.float32)
        ages = [STRIDE * i for i in reversed(range(MEMORY))]
        images = np.array([[inputs.navdp_rgb(self.frames[-1 - a]) if a < len(self.frames) else blank for a in ages]])
        millimetres = np.clip(np.asarray(obs[DEPTH_CAMERA + "_depth"]) * 1000.0, 0, 65535).astype(np.uint16)
        depth = np.array([inputs.navdp_depth(inputs.square(millimetres))])
        goal = np.clip([goal_xy[0], goal_xy[1], 0.0], [0.0, -10.0, -10.0], [10.0, 10.0, 10.0]).astype(np.float32)
        with torch.inference_mode():
            memory = torch.repeat_interleave(self.model.rgbd_encoder(images, depth).float(), SAMPLES, dim=0)
            point = self.model.point_encoder(torch.as_tensor(goal, device=self.device)[None])
            point = torch.repeat_interleave(point.unsqueeze(1), SAMPLES, dim=0)
            action = torch.randn((SAMPLES, HORIZON, 3), device=self.device, generator=self.generator)
            scheduler = self.model.noise_scheduler
            scheduler.set_timesteps(scheduler.config.num_train_timesteps)
            for t in scheduler.timesteps:
                noise = self.model.predict_noise(action, t.unsqueeze(0), point, memory)
                action = scheduler.step(model_output=noise, timestep=t, sample=action).prev_sample
            paths = torch.cumsum(action / 4.0, dim=1)[..., :2]
        self.calls += 1
        return paths.mean(dim=0).float().cpu().numpy()
