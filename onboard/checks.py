"""The robot's own check after a pick (class D: its finger readings, its pointer and head depth; no simulator state).

- fingers: a gripper that closed until its fingers met holds nothing (`opening` <= `EMPTY_M`), and a pick without any
  closed gripper never grasped. On expert chains this flags 3 % of the real lifts (thin rims) and about half of the
  missed ones; a held object that was not lifted looks the same as a lifted one.
- height: the pointer finds the object again; its height above the floor (head depth; the robot's position error does
  not enter) against the height measured before the pick. Raised by `RAISED_M` = lifted.

`verdict`: True lifted, False not held or still at its old height, None unknown (object not visible).
"""
import numpy as np

from onboard import perception as pc

GRIPPERS = ("left_gripper", "right_gripper")
OPEN_M = 0.09  # finger gap of an open gripper (grasp_check.pick)
EMPTY_M = 0.0
RAISED_M = 0.03  # above the depth and pointing noise; the task's own lift test uses 0.01


def openings(obs) -> dict[str, float]:
    """Finger gap per gripper in metres (about 0.10 open; around or below 0 when the fingers met)."""
    return {g: float(obs["qpos"][g][1] - obs["qpos"][g][0]) for g in GRIPPERS}


def fingers_hold(obs) -> bool:
    closed = [v for v in openings(obs).values() if v < OPEN_M]
    return any(v > EMPTY_M for v in closed)


def target_height(obs, pointer, query: str) -> float | None:
    """Height (m) of the pointed target above the floor, or None when it is not visible or has no depth."""
    pixels = None if pointer is None else pointer(obs, query)
    if pixels is None or not len(pixels):
        return None
    points = pc.unproject(obs, pixels)
    points = points[np.isfinite(points).all(axis=1)]
    return float(np.median(points[:, 2])) if len(points) else None


def pick_check(obs, pointer, query: str, height_before: float | None) -> dict:
    hold, now = fingers_hold(obs), target_height(obs, pointer, query)
    rise = None if now is None or height_before is None else now - height_before
    verdict = False if not hold else None if rise is None else bool(rise >= RAISED_M)
    return dict(verdict=verdict, fingers_hold=hold, rise_m=rise,
                openings={k: round(v, 4) for k, v in openings(obs).items()})


def check() -> None:
    """Synthetic: a point raised by 5 cm is a lift, an unchanged one is not, met fingers never are; image size as trained."""
    from onboard import pointers
    from pointing.export import IMAGE_SIZE
    assert pointers.IMAGE_SIZE == IMAGE_SIZE
    down = np.array([[0, -1, 0, 0.0], [-1, 0, 0, 0.0], [0, 0, -1, 2.0], [0, 0, 0, 1.0]])  # camera at 2 m, looking down

    def obs(depth, right):
        return {pc.DEPTH_CAMERA: np.zeros((20, 20, 3), np.uint8), pc.DEPTH_CAMERA + "_depth": np.full((20, 20), depth, np.float32),
                "calibration": {pc.DEPTH_CAMERA: dict(K=np.array([[20.0, 0, 10], [0, 20, 10], [0, 0, 1]]), base_from_camera_cv=down)},
                "qpos": dict(left_gripper=np.array([-0.05, 0.05]), right_gripper=np.array([-right / 2, right / 2]))}

    def pointer(o, query):
        return np.array([[10.0, 10.0]])

    before = target_height(obs(1.2, 0.1), pointer, "x")
    assert np.isclose(before, 0.8, atol=1e-5)
    assert pick_check(obs(1.15, 0.03), pointer, "x", before)["verdict"] is True
    assert pick_check(obs(1.2, 0.03), pointer, "x", before)["verdict"] is False
    assert pick_check(obs(1.15, -0.002), pointer, "x", before)["verdict"] is False
    assert pick_check(obs(1.15, 0.1), pointer, "x", before)["verdict"] is False  # never closed
    assert pick_check(obs(1.15, 0.03), lambda o, q: None, "x", before)["verdict"] is None
    print("checks passed")


if __name__ == "__main__":
    check()
