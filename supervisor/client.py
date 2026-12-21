"""Robot side of `supervisor.serve`: builds one question from what the robot has and returns the answer line.

Images go through the same steps as the training examples (`supervisor.export`): resized to 448 x 252 with an area
filter, then JPEG quality 90.
"""
import base64
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from supervisor import prompt

IMAGE_SIZE = (448, 252)  # supervisor.export.IMAGE_SIZE


def small(rgb: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.resize(np.asarray(rgb), IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def encoded(image, jpeg: bool = True) -> str:
    """base64 of the image file. jpeg False: lossless (the server's check, whose images are decoded training JPEGs)."""
    import cv2
    array = np.asarray(image)
    ok, data = cv2.imencode(".jpg" if jpeg else ".png", cv2.cvtColor(array, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90] if jpeg else [])
    if not ok:
        raise RuntimeError("image could not be encoded")
    return base64.b64encode(data.tobytes()).decode()


def wire(instruction: str, skill: str, steps: int, previous: list[str], report: str, moments: list[dict], wrists: dict,
         jpeg: bool = True) -> dict:
    """moments: oldest first, dict(age, joints with both grippers' finger positions, image)."""
    return dict(instruction=instruction, skill=skill, steps=int(steps), previous=list(previous), report=report,
                moments=[dict(age=int(m["age"]), image=encoded(m["image"], jpeg),
                              joints={k: [float(v) for v in m["joints"][k]] for k in prompt.GRIPPERS}) for m in moments],
                wrists={name: encoded(wrists[name], jpeg) for name in prompt.WRISTS})


class Client:
    def __init__(self, url: str, timeout: float = 300.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def ask(self, instruction, skill, steps, previous, report, history: list[dict]) -> dict:
        """history: `long_horizon.core.packet` frames (age_actions, joints, cameras). -> dict(line, seconds)."""
        moments = [dict(age=f["age_actions"], joints=f["joints"], image=small(f["cameras"]["head_camera"])) for f in history]
        wrists = {name: small(history[-1]["cameras"][name]) for name in prompt.WRISTS}
        body = json.dumps(wire(instruction, skill, steps, previous, report, moments, wrists)).encode()
        try:
            with urlopen(Request(self.url + "/ask", data=body, headers={"Content-Type": "application/json"}),
                         timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:  # a technical error ends the episode; it is never taken as an answer
            raise RuntimeError("supervisor server: " + error.read().decode()[:300]) from error
