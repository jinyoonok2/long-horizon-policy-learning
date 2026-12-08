"""Pointers: (observation, query) -> pixel coordinates (N, 2) as (u, v) in the head depth camera image, or None.

- `DiagnosticPointer` (level O2 only): MolmoSpaces' sampled mask points, passed by the sensors under
  `diagnostic["image_points"]`. It refuses to run at level R.
- The learned pointer (Molmo2, PROJECT_PLAN Next steps 3) plugs in with the same call.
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
