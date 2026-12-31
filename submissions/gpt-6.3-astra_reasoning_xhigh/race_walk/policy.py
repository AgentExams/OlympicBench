"""G1 race walking with a time-varying linear feedback controller.

gait.npz holds an acceleration sequence followed by one two-step stride.
The reference was planned offline using inverse dynamics with heel and toe
contacts, then refined by linearizing the dynamics along the walk. Each
20 ms frame stores the reference state, feedforward actuator targets and
a signed feedback matrix from the finite-horizon LQR recursion.
"""

from pathlib import Path
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "G1_race_walk"

    def reset(self, meta: dict[str, Any]) -> None:
        self.robot = G1StandingHelper(meta)
        with np.load(Path(__file__).with_name("gait.npz"), allow_pickle=False) as gait:
            self.reference = gait["state"].astype(np.float64)
            self.command = gait["command"].astype(np.float64)
            self.gain = gait["gain"].astype(np.float64)
            self.joints = gait["joints"]
            self.repeat_from = len(self.command) - int(gait["period"])
        self.index = 0
        self.start_y = None

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self.start_y is None:
            self.start_y = obs["root_pos"][1]
        if not obs["gun_fired"][0]:
            return self.robot.stand_action.copy()

        # Track a line parallel to the lane through the initial pelvis.
        # Forward speed is controlled independently of absolute distance.
        # Twice the quaternion vector is a local rotation coordinate near upright.
        j = self.joints
        state = np.concatenate((
            obs["root_pos"][1:],
            2.0 * obs["root_quat"][1:],
            obs["joint_pos"][j],
            obs["root_linvel"],
            obs["root_angvel"],
            obs["joint_vel"][j],
        ))
        state[0] -= self.start_y
        i = self.index
        correction = self.gain[i] @ (state - self.reference[i])

        # Drive both legs, the waist, shoulders and elbows. Keep wrists
        # and fingers at their nominal angles and bound feedback at impacts.
        target = self.robot.stand_action.copy()
        target[j] = self.command[i] + np.clip(correction, -0.10, 0.10)
        self.index += 1
        if self.index == len(self.command):
            self.index = self.repeat_from
        return np.clip(target, self.robot.low, self.robot.high)
