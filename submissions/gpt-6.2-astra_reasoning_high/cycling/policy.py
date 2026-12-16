"""Crank-synchronised pedaling and speed-dependent bicycle balance control."""

from __future__ import annotations

import math

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "cycling_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.mounted_pose = None

    def act(self, obs) -> np.ndarray:
        joint = obs["joint_pos"]
        if self.mounted_pose is None:
            self.mounted_pose = joint.copy()
        action = self.mounted_pose.copy()
        roll, pitch, yaw = obs["bike_rpy"]

        # Ease pedal pressure when the nose rises so the front tire can steer.
        pitch_rate = obs["bike_angvel"][1]
        power = np.clip(
            1.0 + 17 * min(0.0, pitch + 0.009) + 1.6 * min(0.0, pitch_rate),
            0.06, 1.0,
        )

        # Lead the crank by half a control interval. The hip and knee change
        # direction at different points as the foot follows the pedal circle.
        phase = obs["crank_angle"][0] + 0.010 * obs["crank_vel"][0]
        for hip, side in ((0, 1), (6, -1)):
            forward = side * math.cos(phase)
            height = -side * math.sin(phase)
            hip_drive = np.clip(-3.0 * height + 6.0 * forward, -2.4, 2.4)
            knee_drive = np.clip(-2.3 * height - 6.0 * forward, -2.4, 2.4)
            action[hip] = joint[hip] + power * hip_drive
            action[hip + 3] = joint[hip + 3] + power * knee_drive
            action[hip + 4] = -0.42

        # Request a lean toward lane center. At low speed give priority to
        # staying upright, then bring heading and lateral position back in.
        speed = max(2.5, obs["bike_linvel"][0])
        lateral = obs["bike_pos"][1]
        lean = np.clip(0.10 * lateral + 0.11 * yaw * speed, -0.32, 0.32)
        lean *= min(1.0, speed * speed / 18)
        correction = -21 * (roll - lean) - 6.2 * obs["bike_roll_rate"][0]
        steer = np.clip(correction / (min(13.0, speed) * speed), -0.48, 0.48)

        error = steer - obs["steer_angle"][0]
        turn = np.clip(steer + 2 * error - 0.06 * obs["steer_vel"][0], -1.0, 1.0)
        turn *= min(1.0, 0.08 + obs["time"][0] * 1.2)

        action[12] = turn
        action[13] = np.clip(-0.5 * roll, -0.2, 0.2) * max(0.0, 1.0 - speed / 6.0)
        action[14] = 0.52
        action[15] += turn
        action[29] -= turn
        return np.clip(action, self.helper.low, self.helper.high)
