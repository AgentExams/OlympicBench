"""25 m sprint with a mirrored pull, two kicks per cycle and lane feedback."""

from __future__ import annotations

from typing import Any

import numpy as np
from olympics.sdk import AthletePolicy


# Fourier coefficients of one half-second cycle, fitted in local rollouts.
# Each row is the mean followed by cos/sin pairs for harmonics 1, 2 and 3.
_STROKE = np.array([
    [-0.237959,  0.052316, -0.121015, -0.077901,  0.207019,  0.004579,  0.034930],  # hip pitch
    [ 0.375462,  0.121912,  0.088468, -0.116371,  0.267563,  0.001808, -0.112608],  # hip roll
    [-0.016423, -0.014501,  0.084589, -0.016345,  0.359353, -0.040250, -0.016969],  # knee
    [-0.077601,  0.171079,  0.418587, -0.134063,  0.137292,  0.046039,  0.033792],  # waist pitch
    [ 0.189244,  0.002502,  0.647469,  0.471453,  0.174531, -0.101956,  0.061321],  # shoulder pitch
    [ 1.240198, -1.731180, -0.092178,  0.205417,  0.160698, -0.019630, -0.054988],  # shoulder roll
    [-0.001728, -0.500987,  0.738260, -0.183699,  0.308707,  0.241591,  0.018533],  # shoulder yaw
    [ 1.857344, -0.351972,  0.643766,  0.419662,  0.182795,  0.003454, -0.118530],  # elbow
    [ 0.434948, -0.301464,  0.230809,  0.109652,  0.078305, -0.009821,  0.194363],  # wrist pitch
    [ 0.226552, -0.312254,  0.104265, -0.020856, -0.053777, -0.012293, -0.010877],  # wrist yaw
])


class SubmittedPolicy(AthletePolicy):
    name = "Surface Sprint"

    def reset(self, meta: dict[str, Any]) -> None:
        self._low = meta["action_low"]
        self._high = meta["action_high"]
        self._phase = 0
        self._course_error = 0.0
        self._reach_steps = 0
        self._glide: np.ndarray | None = None

        # Precompute the reference motion. The shoulder sweep moves the
        # wrists aft during the submerged part of the elbow/wrist cycle.
        steps = round(0.50 / meta["control_dt"])
        angle = 2 * np.pi * np.arange(steps) / steps
        basis = [np.ones(steps)]
        for k in (1, 2, 3):
            basis.extend((np.cos(k * angle), np.sin(k * angle)))
        motion = (_STROKE @ basis).T

        cycle = np.zeros((steps, meta["action_dim"]))
        cycle[:, [0, 1, 3, 14, 15, 16, 17, 18, 20, 21]] = motion
        # Reflect the legs and arms in the sagittal plane. The waist
        # pitch is shared. Roll and yaw have opposite signs on the right.
        cycle[:, 6:12] = cycle[:, 0:6]
        cycle[:, 29:36] = cycle[:, 15:22]
        cycle[:, [7, 30, 31, 35]] *= -1
        self._cycle = np.clip(cycle, self._low, self._high)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        phase = self._phase
        self._phase = (phase + 1) % len(self._cycle)
        distance = float(obs["distance_to_finish"][0])
        if distance <= 0 and self._glide is None:
            # Stop driving into the pad during the post-touch glide.
            self._glide = np.clip(obs["joint_pos"], self._low, self._high)
        if self._glide is not None:
            return self._glide.copy()

        action = self._cycle[phase].copy()
        # Torso local +Z points down the lane. Counter the cross-current
        # and aim gently back towards the centre, filtering stroke motion.
        heading_y = float(obs["torso_xmat"][5])
        current_y = float(obs["pool_current"][1])
        offset = float(obs["lane_offset_y"][0])
        error = heading_y + current_y / 1.4 + 0.10 * offset
        self._course_error = 0.90 * self._course_error + 0.10 * error
        action[13] = np.clip(-0.50 * self._course_error, -0.042, 0.042)

        if distance < 1.05:
            # Curl the fingers to let a palm make the touch.
            action[25:29] = (-1.3, -1.2, -1.3, -1.2)
            action[39:43] = -action[25:29]

        # Begin the reach earlier in the recovery if the pad is already close.
        early_reach = phase == 10 and distance <= 0.30
        if self._reach_steps or early_reach or (phase == 12 and distance <= 0.60):
            self._reach_steps += 1
            action[14] = -0.14
            action[15:22] = (-0.05, 2.25, 1.57, 0.65, 0, 0, 0.1)
            action[29:36] = (-0.05, -2.25, -1.57, 0.65, 0, 0, -0.1)
            # Coast briefly, resuming the kick if still short of the pad.
            if 12 < self._reach_steps < 25:
                action[:6] = (-0.25, 0.14, 0, 0.22, 0, 0)
                action[6:12] = (-0.25, -0.14, 0, 0.22, 0, 0)
        return np.clip(action, self._low, self._high)
