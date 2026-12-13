"""Pointers: (observation, query) -> pixel coordinates (N, 2) as (u, v) in the head depth camera image, or None.

- `DiagnosticPointer` (level O2 only): MolmoSpaces' sampled mask points, passed by the sensors under
  `diagnostic["image_points"]`. It refuses to run at level R.
- `LearnedPointer` (level R): Molmo2-4B + our LoRA adapter from `pointing.train`, same call.
"""
import numpy as np

from onboard.perception import DEPTH_CAMERA

QUERY_NAMES = {"the door handle": "door_handle"}


class DiagnosticPointer:
    name = "diagnostic_o2"

    def __call__(self, obs, query: str):
        points = obs["diagnostic"].get("image_points")
        if points is None:
            raise RuntimeError("DiagnosticPointer needs level O2 (simulator image points)")
        entry = points.get(QUERY_NAMES.get(query, "pickup_obj"), {}).get(DEPTH_CAMERA)
        if entry is None:
            return None
        n = int(np.asarray(entry["num_points"]).reshape(-1)[0])
        if n == 0:
            return None
        xy = np.asarray(entry["points"], dtype=float)[:n]
        h, w = obs[DEPTH_CAMERA + "_depth"].shape[:2]
        return np.c_[xy[:, 0] * w, xy[:, 1] * h]


class LearnedPointer:
    """Level R pointer: Molmo2-4B with our LoRA adapter (`pointing.train`) on the head depth camera's RGB, resized
    to the training frame size (`pointing.export.IMAGE_SIZE`, same INTER_AREA resize); points are scaled back to
    the camera image. No answer point -> None (not visible)."""
    name = "molmo2_lora"

    def __init__(self, adapter: str, device: str = "cuda"):
        from peft import PeftModel
        from pointing import molmo2
        self.processor, base = molmo2.load(device, "bfloat16")
        self.model = PeftModel.from_pretrained(base, adapter).eval()

    def __call__(self, obs, query: str):
        import cv2
        from PIL import Image
        from pointing import molmo2
        from pointing.export import IMAGE_SIZE
        rgb = np.asarray(obs[DEPTH_CAMERA])
        h, w = rgb.shape[:2]
        image = Image.fromarray(cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA))
        points = molmo2.parse(molmo2.generate(self.processor, self.model, image, query), *IMAGE_SIZE)
        if not len(points):
            return None
        return points * [w / IMAGE_SIZE[0], h / IMAGE_SIZE[1]]
