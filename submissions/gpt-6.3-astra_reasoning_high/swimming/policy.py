"""Freestyle sprint controller."""
import numpy as np
from olympics.sdk import AthletePolicy


class SubmittedPolicy(AthletePolicy):
    name = "swimming_submission"

    def reset(self, meta) -> None:
        self.lo = np.array(meta["action_low"])
        self.hi = np.array(meta["action_high"])
        self.steer = 0.0

    def act(self, obs) -> np.ndarray:
        t = obs["time"].item()
        a = np.zeros(43)

        # The torso's local z axis points toward the head in the prone pose.
        # Filter lateral heading and position to avoid chasing each kick.
        heading = obs["torso_xmat"].reshape(3, 3)[1, 2]
        error = 2.4 * heading + 0.67 * obs["root_pos"][1] + 1.6 * obs["pool_current"][1]
        self.steer += 0.12 * (error - self.steer)
        a[13] = np.clip(self.steer, -0.38, 0.38)

        # Alternate the leading leg on successive synchronized arm sweeps.
        period = 0.64
        kick = 2 * np.pi * 2.5 * t / period
        stroke = 2 * np.pi * t / period + np.pi
        sweep = np.cos(stroke)
        elbow = 1.2 - 1.45 * np.sin(stroke + 0.1)
        for i, side in enumerate((1, -1)):
            leg = 6 * i
            a[leg] = -0.52 + side * np.sin(kick)
            a[leg + 1] = 0.06 * side
            a[leg + 3] = 0.28 + 0.36 * side * np.sin(kick - 0.6)
            a[leg + 4] = 0.5

            # Bend the elbows during the pull and extend during recovery.
            arm = 15 + 14 * i
            a[arm] = -0.55 * sweep
            a[arm + 1] = side * (1.40 + 1.25 * sweep)
            a[arm + 2] = side * 1.1 * sweep
            a[arm + 3] = elbow

        return np.clip(a, self.lo, self.hi)
