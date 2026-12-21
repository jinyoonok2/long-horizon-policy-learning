"""Pointers: (observation, query) -> pixel coordinates (N, 2) as (u, v) in the head depth camera image, or None.

- `DiagnosticPointer` (level O2 only): MolmoSpaces' sampled mask points, passed by the sensors under
  `diagnostic["image_points"]`. It refuses to run at level R.
- `LearnedPointer` (level R): Molmo2-4B + our LoRA adapter from `pointing.train` behind `pointing.serve`, same call.
"""
import numpy as np

from onboard.perception import DEPTH_CAMERA

QUERY_NAMES = {"the door handle": "door_handle"}
IMAGE_SIZE = (640, 360)  # pointing.export.IMAGE_SIZE (checked in onboard.checks)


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
    """Level R pointer: Molmo2-4B with our LoRA adapter (`pointing.train`), asked through `pointing.serve`. The head
    depth camera's RGB is resized to the training frame size (`pointing.export.IMAGE_SIZE`, same INTER_AREA resize);
    points are scaled back to the camera image. No answer point -> None (not visible)."""
    name = "molmo2_4b_lora"

    def __init__(self, url: str, timeout: float = 300.0):
        self.url, self.timeout, self.calls = url.rstrip("/"), timeout, 0

    def __call__(self, obs, query: str):
        import base64
        import json
        from urllib.request import Request, urlopen
        import cv2
        from pointing import molmo2
        rgb = np.asarray(obs[DEPTH_CAMERA])
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        png = cv2.imencode(".png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))[1].tobytes()
        body = json.dumps(dict(image=base64.b64encode(png).decode(), query=query)).encode()
        with urlopen(Request(self.url + "/point", data=body, headers={"Content-Type": "application/json"}),
                     timeout=self.timeout) as response:
            text = json.load(response)["text"]
        self.calls += 1
        points = molmo2.parse(text, *IMAGE_SIZE)
        return points * [w / IMAGE_SIZE[0], h / IMAGE_SIZE[1]] if len(points) else None
