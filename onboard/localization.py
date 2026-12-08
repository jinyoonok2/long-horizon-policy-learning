"""The robot's own pose estimate in the setup map (decision 3): true pose + slowly varying localization error.

Base level = AMCL pose tracking with a 2D LiDAR in an occupancy map: location RMSE about 10.5 cm and yaw RMSE
about 1.5 degrees (Kuang et al., IR-MCL, RA-L 2023, Table II: AMCL 5,000-10,000 particles, IPBLab dataset,
10.45-10.50 cm / 1.52 deg). Levels none / base / 2x scale these standard deviations by 0 / 1 / 2.

The error is not white noise: a map-based localizer is wrong by a similar offset for a while. Each component
(x, y in the map frame; yaw) is a stationary first-order Gauss-Markov process with the base standard deviation
and a correlation time of 2 s (our assumption; reported with the levels). Wheel odometry between control steps
is taken as exact; the robot's estimate at each step is true pose + current error.

    est = PoseEstimator(level="base", seed=house * 100 + trial, dt=0.1)
    est.reset(true_xyyaw); noisy = est.step(true_xyyaw)   # every control step
"""
import numpy as np

SIGMA_XY_M = 0.105
SIGMA_YAW_RAD = np.deg2rad(1.52)
CORRELATION_TIME_S = 2.0
LEVELS = {"none": 0.0, "base": 1.0, "2x": 2.0}


class PoseEstimator:
    def __init__(self, level: str = "base", seed: int = 0, dt: float = 0.1,
                 correlation_time_s: float = CORRELATION_TIME_S):
        self.scale = LEVELS[level]
        self.sigma = self.scale * np.array([SIGMA_XY_M, SIGMA_XY_M, SIGMA_YAW_RAD])
        self.a = float(np.exp(-dt / correlation_time_s))
        self.rng = np.random.default_rng(seed)
        self.error = np.zeros(3)

    def reset(self, true_xyyaw) -> np.ndarray:
        """Start of an episode: error drawn from the stationary distribution."""
        self.error = self.rng.standard_normal(3) * self.sigma
        return self.estimate(true_xyyaw)

    def step(self, true_xyyaw) -> np.ndarray:
        self.error = self.a * self.error + np.sqrt(1 - self.a ** 2) * self.sigma * self.rng.standard_normal(3)
        return self.estimate(true_xyyaw)

    def estimate(self, true_xyyaw) -> np.ndarray:
        x, y, yaw = np.asarray(true_xyyaw, float)[:3]
        ex, ey, eyaw = self.error
        return np.array([x + ex, y + ey, np.arctan2(np.sin(yaw + eyaw), np.cos(yaw + eyaw))])


def check(steps: int = 200_000, dt: float = 0.1) -> None:
    """Long run: the error statistics match the target standard deviations and correlation time."""
    est = PoseEstimator("base", seed=0, dt=dt)
    est.reset(np.zeros(3))
    errs = np.array([est.step(np.zeros(3)) for _ in range(steps)])
    std = errs.std(0)
    lag = int(CORRELATION_TIME_S / dt)
    corr = np.corrcoef(errs[:-lag, 0], errs[lag:, 0])[0, 1]
    print(f"std x {std[0] * 100:.1f} cm, y {std[1] * 100:.1f} cm, yaw {np.rad2deg(std[2]):.2f} deg; "
          f"autocorrelation at {CORRELATION_TIME_S:.0f} s {corr:.2f} (target {np.exp(-1):.2f})")


if __name__ == "__main__":
    check()
