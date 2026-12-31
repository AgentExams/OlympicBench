"""Position controller for the G1 ski jump, with distance and contact triggers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy


# Symmetric joint targets in radians. Columns are hip pitch, knee, ankle
# pitch, waist pitch, shoulder pitch, shoulder roll magnitude and elbow.
_GATE = np.array([0.00, 0.00, 0.00, 0.00, 0.20, 0.20, 1.28])
_TUCK = np.array([-1.50, 1.50, -0.50, 0.45, 0.05, 0.23, 1.28])
_LOAD = np.array([-1.52, 1.55, -0.64, 0.25, 0.05, 0.23, 1.28])
_PUSH = np.array([-0.25, 0.04, -0.185, 0.50, 0.05, 0.23, 1.28])
_RISE = np.array([-0.72, 0.12, -0.86, 0.00, 0.10, 0.30, 1.28])
_GLIDE = np.array([-0.72, 0.28, -0.82, 0.20, 0.10, 0.30, 1.28])
_LAND = np.array([0.04, 0.90, -0.60, -0.34, 0.50, 0.42, 1.28])
_RECOVER = np.array([-0.18, 0.69, -0.76, -0.48, -0.70, 0.94, 1.28])


def _unit(x: float) -> float:
    return min(1.0, max(0.0, x))


def _smooth(x: float) -> float:
    u = _unit(x)
    return u * u * (3.0 - 2.0 * u)


def _blend(start: np.ndarray, end: np.ndarray, u: float) -> np.ndarray:
    return (1.0 - u) * start + u * end


class SubmittedPolicy(AthletePolicy):
    name = "ski_jumping"

    def reset(self, meta: dict[str, Any]) -> None:
        self.low = np.asarray(meta["action_low"])
        self.high = np.asarray(meta["action_high"])
        self.dt = float(meta["control_dt"])
        self.push_time: float | None = None
        self.approach_time: float | None = None
        self.contact_time: float | None = None

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = obs["time"][0]
        remaining = obs["table_dist"][0]
        if self.push_time is None and remaining <= 0.83:
            self.push_time = t

        spread = 0.0
        yaw = 0.35
        if self.push_time is None:
            # Keep the skis evenly loaded on the steep part. Shift forward
            # only on the final table, using distance to allow gate variation.
            if remaining >= 3.0:
                pose = _blend(_GATE, _TUCK, _smooth((t - 0.10) / 1.50))
            else:
                pose = _blend(_TUCK, _LOAD, _smooth((3.0 - remaining) / 1.70))
        else:
            elapsed = t - self.push_time
            if self.approach_time is None and elapsed > 0.65:
                # Measure how fast the gap to the hill is shrinking. Start
                # the landing motion a little higher on a fast descent.
                vx, _, vz = obs["root_linvel"]
                closing_speed = -(vz + math.tan(obs["slope_angle_rad"][0]) * vx)
                extra_height = min(0.30, 0.70 * max(0.0, closing_speed - 3.5))
                if closing_speed > 0 and obs["height_above_slope"][0] < 2.24 + extra_height:
                    self.approach_time = t

            if self.approach_time is not None:
                # Close the V before the body finishes rotating for impact.
                approach = t - self.approach_time + self.dt
                spread = max(0.0, 1.0 - approach / 0.22)
                pose = _blend(_GLIDE, _LAND, _unit(approach / 0.32))
            elif elapsed <= 0.12:
                # Extend over two control steps, then hold through release.
                pose = _blend(_LOAD, _PUSH, _unit((elapsed + self.dt) / 0.04))
            else:
                # The projected ski angle changes with pitch. Reduce hip
                # yaw as the knees flex to keep the tips about 32 deg apart.
                spread = _unit((elapsed - 0.12) / 0.16)
                glide = _unit((elapsed - 0.35) / (1.12 - 0.35))
                yaw = 0.42 * (1.0 - glide) + 0.35 * glide
                pose = _blend(_PUSH, _blend(_RISE, _GLIDE, glide), spread)

        # First ski contact precedes full compression. Give the knees time
        # to absorb the impact, then bring the arms out for balance.
        if obs["phase"][0] == 2.0:
            if self.contact_time is None:
                self.contact_time = t
            recovery = _unit((t - self.contact_time + self.dt - 0.11) / 0.16)
            if recovery > 0.0:
                pose = _blend(_LAND, _RECOVER, recovery)

        hip, knee, ankle, waist, shoulder, arm_roll, elbow = pose

        # At the 14 to 10 degree transition the front edge projects about
        # 0.90 m ahead of the ankle. Unload the tips if they will cross
        # the joint in the first half of this control interval.
        if 3.9 < remaining < 4.8:
            binding_x = 0.5 * (obs["left_foot_pos"][0] + obs["right_foot_pos"][0])
            tip_gap = -3.20 - (binding_x + 0.90)
            if 0.0 < tip_gap < 0.5 * self.dt * obs["root_linvel"][0]:
                ankle -= 0.022

        roll = 0.12 * spread
        turn = yaw * spread
        action = np.zeros(43)
        action[:6] = hip, roll, turn, knee, ankle, -roll
        action[6:12] = hip, -roll, -turn, knee, ankle, roll
        action[14:19] = waist, shoulder, arm_roll, 0.0, elbow
        action[29:33] = shoulder, -arm_roll, 0.0, elbow
        action[24], action[38] = 1.04, -1.04  # Neutral thumb flexion.
        return np.clip(action, self.low, self.high)
