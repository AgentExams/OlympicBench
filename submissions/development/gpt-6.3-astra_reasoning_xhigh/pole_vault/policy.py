"""A two-foot pole vault with a forward tuck and a back landing."""

from __future__ import annotations

from typing import Any

import numpy as np
from olympics.sdk import AthletePolicy


# Joint targets in radians. Tick 1 commands the first 20 ms interval.
# Columns are tick, hip pitch, knee, ankle pitch, waist pitch, shoulder pitch,
# elbow, and shoulder roll. The right side mirrors the left.
_KEYFRAMES = np.array([
    # Swing the tip down while starting the countermovement.
    [ 0,        0,         0,         0,          0,       -1,    -0.1,   0.1],
    [ 8,  -0.6343,    0.4312,   -0.2595,     0.0422,  -0.4216,  0.9237,   0.1],
    [12,  -0.9357,    1.0001,     -0.54,   -0.12945,  -0.9738,  1.0747,   0.1],
    # Follow through the bend and initial recoil with both wrists attached.
    [15, -1.16175,  1.426775, -0.750375, -0.2581875,  -0.5535,  0.7925,   0.1],
    # Sweep the arms back and load the legs.
    [23,     -2.1,      2.15,     -0.87,       0.15,      0.8,     0.6,  0.38],
    [26,     -2.1,      2.15,     -0.87,       0.15,      0.8,     0.6,  0.38],
    [29,    -2.21,    2.0995,  -0.87267,     0.2256,   0.5823,  0.7654,  0.38],
    # Drive the hips, then extend the knees and finish through the ankles.
    [30,   0.3712,    2.0319,   -0.7621,    -0.1839,  -1.4663, -0.4903,  0.38],
    [32,   0.1214,    2.0224,   -0.7404,    -0.3005,  -1.9421, -0.5176,  0.38],
    [33,   0.3229,    2.0878,  -0.87267,     -0.379,  -1.4122, -0.4094,  0.38],
    [34,   0.1427,   -0.0528,    -0.488,     -0.203,  -1.5142, -0.1882,  0.38],
    [35,   0.1444, -0.087267,   -0.3333,    -0.3127,  -1.7394, -0.1818,  0.38],
    [36,   0.2547, -0.087267,   -0.1048,     -0.223,  -1.6674,  -0.352,  0.38],
    [38,   0.2534, -0.087267,    0.5037,    -0.4232,  -1.4647, -0.6904,  0.38],
    # Draw the knees up, keep the arms clear, then open onto the mat.
    [45,   -2.489,     2.658,     -0.61,      -0.02,    -0.17,   1.802, 1.357],
    [82,   -2.489,     2.658,     -0.61,      -0.02,    -0.17,   1.802, 1.357],
    [98,    -0.65,      0.85,     -0.25,        0.1,     -0.7,     0.3,  0.45],
])
_RELEASE_TICK = 15


class SubmittedPolicy(AthletePolicy):
    """Play the optimized trajectory against the observed clock, then hold the landing."""

    name = "G1_tuck_vault"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dt = float(meta["control_dt"])
        ticks = np.arange(1, int(_KEYFRAMES[-1, 0]) + 1)
        targets = np.zeros((len(ticks), meta["action_dim"]))
        for joint, values in zip((0, 3, 4, 14, 15, 18, 16), _KEYFRAMES[:, 1:].T):
            targets[:, joint] = np.interp(ticks, _KEYFRAMES[:, 0], values)

        # Open the shoulders immediately at release and turn the palms out.
        released = ticks > _RELEASE_TICK
        targets[released & (ticks <= 23), 16] = 0.38
        targets[:, 21] = np.where(released, 0.25, 0.30)
        targets[:, 23] = 0.5
        targets[:, [6, 9, 10, 29, 32]] = targets[:, [0, 3, 4, 15, 18]]
        targets[:, [30, 35, 37]] = -targets[:, [16, 21, 23]]
        targets[:, 43] = released
        self.actions = np.clip(targets, meta["action_low"], meta["action_high"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        tick = round(float(obs["time"][0]) / self.dt)
        return self.actions[min(tick, len(self.actions) - 1)].copy()
