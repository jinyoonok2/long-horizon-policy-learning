"""Information boundary: simulator observation -> what the robot itself has (DATASET.md, information policy v1).

Every model and skill of the baseline system sees only `Sensors.read(raw)`. It keeps realistic content and
drops the rest by whitelist:

- class A: the instruction (`instruction`)
- class B: RGB of the MolmoBot cameras and the head depth camera, head depth in metres (0 = no return),
  joint positions and velocities (no base joints: in MolmoSpaces they are the exact world pose), the step count,
  camera calibration relative to the robot base (`calibration[cam]`: `K` for the real image size and
  `base_from_camera_cv`, OpenCV axes)
- class D: the robot's pose in the setup map (`pose_estimate`, x y yaw); it also fills `qpos["base"]`, which
  MolmoBot reads as state

Diagnostic levels (PROJECT_PLAN, Evaluation) add named privileged content, never mixed into the keys above:
`R` none; `O1` exact pose (pose_estimate = true pose); `O2` O1 + simulator image points
(`diagnostic["image_points"]`, MolmoSpaces' sampled mask points). O3 (exact approach poses) comes with the
evaluation code. Only this module, `localization`, `setup_map` and `rollout` read simulator state;
`python -m onboard.guard` checks the model code.

    sensors = Sensors(instruction, level="R", localization="base", seed=seed, dt=0.1)
    obs = sensors.reset(raw)        # first observation of an episode
    obs = sensors.read(raw)         # every later control step
    world_delta = sensors.base_command(obs_delta_xyyaw, raw)   # actuator side (rollout only)
"""
import math

import numpy as np

from onboard.localization import PoseEstimator

LEVELS = ("R", "O1", "O2")
RGB = ("head_camera", "head_depth_camera", "wrist_camera_l", "wrist_camera_r")
DEPTH = ("head_depth_camera_depth",)
JOINTS = ("torso", "head", "left_arm", "right_arm", "left_gripper", "right_gripper")
DEPTH_RANGE_M = (0.05, 10.0)
KEYS = frozenset((*RGB, *DEPTH, "qpos", "qvel", "calibration", "pose_estimate", "step", "instruction",
                  "diagnostic"))
# Simulator truth that MolmoSpaces puts in observations (class E). The whitelist drops it; the names are kept
# so that the guard can flag them in model code and the observation can explain a refused key.
PRIVILEGED = frozenset((
    "robot_base_pose", "door_state", "task_info", "env_states", "object_poses", "object_image_points",
    "policy_phase", "policy_num_retries", "tcp_pose", "left_tcp_pose", "right_tcp_pose", "grasp_state_pickup_obj",
    "grasp_state_place_receptacle", "rby1_left_grasp_state", "rby1_right_grasp_state", "grasp_pose",
    "obj_start_pose", "obj_end_pose", "pickup_obj_pose", "robot_state"))


class PrivilegedKey(KeyError):
    pass


class Observation(dict):
    """A plain dict of realistic content; asking for simulator truth raises with the reason."""

    def __missing__(self, key):
        if key in PRIVILEGED or str(key).startswith("sensor_param"):
            raise PrivilegedKey(f"{key!r} is simulator truth (class E) and is not an onboard input")
        raise KeyError(key)


def unbatch(raw):
    return raw[0] if isinstance(raw, (list, tuple)) else raw


def xyyaw(pose7) -> np.ndarray:
    """MolmoSpaces 7D pose (x y z qw qx qy qz) -> planar x, y, yaw."""
    p = np.asarray(pose7, dtype=float)
    w, x, y, z = p[3:7]
    return np.array([p[0], p[1], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])


def planar_matrix(pose) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)


def intrinsics(sensor_K, image_hw) -> np.ndarray:
    """MolmoSpaces' CameraParameterSensor builds K for its default 480 x 480 resolution, not the rendered image.
    Its cy / fy is still tan(fovy / 2), so K is rebuilt for the real image (square pixels, centred)."""
    K = np.asarray(sensor_K, dtype=float)
    tan_half = K[1, 2] / K[1, 1]
    h, w = image_hw
    f = (h / 2.0) / tan_half
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Sensors:
    def __init__(self, instruction: str, level: str = "R", localization: str = "base", seed: int = 0,
                 dt: float = 0.1):
        if level not in LEVELS:
            raise ValueError(f"Information level must be one of {LEVELS}")
        if not instruction.strip():
            raise ValueError("Instruction required")
        self.instruction, self.level = instruction, level
        self.estimator = PoseEstimator("none" if level != "R" else localization, seed=seed, dt=dt)
        self.steps = 0
        self.dropped: set[str] = set()

    def reset(self, raw) -> Observation:
        self.steps = 0
        self.estimator.reset(self._true_pose(unbatch(raw)))
        return self._build(unbatch(raw), self.estimator.estimate(self._true_pose(unbatch(raw))))

    def read(self, raw) -> Observation:
        self.steps += 1
        raw = unbatch(raw)
        return self._build(raw, self.estimator.step(self._true_pose(raw)))

    @staticmethod
    def _true_pose(raw) -> np.ndarray:
        return xyyaw(raw["robot_base_pose"])

    def base_command(self, delta, raw) -> np.ndarray:
        """Actuator side. A skill asks for a planar move in its own map frame (from its pose estimate). The robot
        executes it in its body frame, so the move lands in the world rotated by the yaw error. RB-Y1 base joints
        take world-frame deltas, hence: map delta -> body frame (estimated yaw) -> world (true yaw)."""
        dx, dy, dyaw = np.asarray(delta, dtype=float)
        true_yaw = self._true_pose(unbatch(raw))[2]
        est_yaw = self.estimator.estimate(self._true_pose(unbatch(raw)))[2]
        turn = true_yaw - est_yaw
        c, s = math.cos(turn), math.sin(turn)
        return np.array([c * dx - s * dy, s * dx + c * dy, dyaw])

    def _build(self, raw, estimate) -> Observation:
        obs = Observation(step=self.steps, instruction=self.instruction, pose_estimate=estimate.copy())
        for name in RGB:
            if name in raw:
                image = np.asarray(raw[name])
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError("Expected uint8 RGB: " + name)
                obs[name] = image
        for name in DEPTH:
            if name in raw:
                depth = np.asarray(raw[name], dtype=np.float32).copy()
                depth[(depth < DEPTH_RANGE_M[0]) | (depth > DEPTH_RANGE_M[1]) | ~np.isfinite(depth)] = 0.0
                obs[name] = depth
        qpos = raw["qpos"]
        obs["qpos"] = {g: np.asarray(qpos[g], dtype=np.float32).copy() for g in JOINTS if g in qpos}
        obs["qpos"]["base"] = estimate.astype(np.float32)
        if "qvel" in raw:
            obs["qvel"] = {g: np.asarray(raw["qvel"][g], dtype=np.float32).copy() for g in JOINTS
                           if g in raw["qvel"]}
        world_from_base = planar_matrix(self._true_pose(raw))
        calibration = {}
        for name in RGB:
            param = raw.get("sensor_param_" + name)
            if param is None:
                continue
            # Relative to the robot base, so it carries the head/arm kinematics but not the robot's world pose.
            # MolmoSpaces' "cam2world_gl" is the camera pose in the OpenCV convention (x right, y down, z forward).
            base_from_camera = np.linalg.solve(world_from_base, np.asarray(param["cam2world_gl"], dtype=float))
            calibration[name] = dict(K=intrinsics(param["intrinsic_cv"], np.asarray(raw[name]).shape[:2]),
                                     base_from_camera_cv=base_from_camera)
        obs["calibration"] = calibration
        obs["diagnostic"] = self._diagnostic(raw)
        self.dropped.update(k for k in raw if k not in KEYS and k not in RGB and not k.startswith("sensor_param_"))
        return obs

    def _diagnostic(self, raw) -> dict:
        extra = {}
        if self.level in ("O1", "O2"):
            extra["exact_pose"] = self._true_pose(raw)
        if self.level == "O2" and "object_image_points" in raw:
            extra["image_points"] = raw["object_image_points"]
        return extra


def check() -> None:
    """Synthetic raw observation with every privileged key: only realistic keys survive, base is the estimate,
    calibration is independent of the robot's world pose, and the base command rotates by the yaw error."""
    rng = np.random.default_rng(0)
    yaw = 0.7
    pose7 = [2.0, -1.0, 0.0, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    cam_in_base = planar_matrix((0.1, 0.0, 0.2)) @ np.diag([1, -1, -1, 1.0])  # any rigid pose
    raw = {k: np.zeros(3) for k in PRIVILEGED}
    raw.update(robot_base_pose=np.array(pose7), head_camera=np.zeros((4, 4, 3), np.uint8),
               head_depth_camera_depth=np.array([[0.01, 1.0], [11.0, np.nan]], np.float32),
               qpos={"base": np.array([2.0, -1.0, yaw]), **{g: rng.random(3) for g in JOINTS}},
               sensor_param_head_camera=dict(intrinsic_cv=[[100.0, 0, 240], [0, 100.0, 240], [0, 0, 1]],
                                             cam2world_gl=planar_matrix(xyyaw(pose7)) @ cam_in_base))
    sensors = Sensors("Pick up the mug in the kitchen", level="R", localization="base", seed=1)
    obs = sensors.reset([raw])
    assert set(obs) <= KEYS and not set(obs) & PRIVILEGED, set(obs)
    assert not obs["diagnostic"]
    for key in ("robot_base_pose", "object_image_points", "sensor_param_head_camera"):
        try:
            obs[key]
        except PrivilegedKey:
            pass
        else:
            raise AssertionError(key)
    assert np.allclose(obs["qpos"]["base"], obs["pose_estimate"]) and not np.allclose(obs["pose_estimate"],
                                                                                       xyyaw(pose7))
    assert np.allclose(obs["calibration"]["head_camera"]["base_from_camera_cv"], cam_in_base)
    f = (4 / 2) / (240 / 100)  # 4 x 4 image; the sensor's K was built for 480 x 480 (cy / fy = tan(fovy / 2))
    assert np.allclose(obs["calibration"]["head_camera"]["K"], [[f, 0, 2], [0, f, 2], [0, 0, 1]])
    assert obs["head_depth_camera_depth"].tolist() == [[0.0, 1.0], [0.0, 0.0]]
    error = xyyaw(pose7)[2] - obs["pose_estimate"][2]
    command = sensors.base_command([0.05, 0.0, 0.0], raw)
    assert np.isclose(math.atan2(command[1], command[0]), error) and np.isclose(np.hypot(*command[:2]), 0.05)
    exact = Sensors("x", level="O2").reset(raw)
    assert np.allclose(exact["pose_estimate"], xyyaw(pose7)) and "image_points" in exact["diagnostic"]
    print("sensors check passed; dropped:", ", ".join(sorted(sensors.dropped)))


if __name__ == "__main__":
    check()
