"""Rotational shot put for the G1 with Dex3 hands.

The first 0.38 s are a backswing, pivot and accelerating arm sweep.
Feedback trims the last push and sets the stance for the follow-through.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# Position targets at 50 Hz. Each row gives the duration, waist (yaw,
# roll, pitch) and throwing arm (shoulder pitch, roll, yaw, elbow and
# wrist roll, pitch, yaw). The legs and free arm resist the rotation.
_SWING = (
    (6, (-0.020545, -0.136098, 0.294950),
     (1.611499, -0.575853, 0.833129, 1.601353, 0.699586, 1.346682, 1.204261)),
    (4, (-0.046370, 0.159174, -0.394440),
     (-1.283970, -0.674836, 0.480169, 1.454855, 0.146883, -0.938407, 0.351339)),
    (5, (1.105892, 0.152766, 0.454764),
     (-0.916626, -0.241445, 1.687878, 0.885660, 0.052481, -0.572767, -0.090466)),
    (2, (1.567663, -0.367381, -0.261896),
     (-2.122463, -1.506185, -0.078859, -0.479288, 0.236273, -0.095350, 0.136234)),
    (1, (1.430000, -0.412400, -0.072832),
     (-1.360944, -1.145226, -0.613614, -0.806205, 0.200342, 0.023768, 0.539325)),
    (1, (1.082261, -0.412400, -0.072832),
     (-1.360944, -1.145226, -0.613614, -0.806205, 0.470000, 0.023768, 0.539325)),
)

# Two 100 ms phases to catch the turn and transfer weight back to both
# feet. Columns are left hip pitch/roll, left ankle pitch,
# right hip roll, right ankle pitch, waist yaw/roll, right shoulder pitch.
_RECOVERY_JOINTS = [0, 1, 4, 7, 10, 12, 13, 29]
_CATCH = np.array([
    -0.11825, 0.09472, -0.05665, 0.01275, 0.10597, 1.18981, 0.05910, -1.00043
])
_SETTLE = np.array([
    -0.00912, 0.03013, 0.19952, -0.00564, -0.02665, 1.21433, 0.03320, -1.30868
])
_TILT_GAIN = np.array([
    -0.05731, 0.11504, -0.07466, 0.03733, -0.02721, -0.03198, -0.05306, 0.14036
])


class SubmittedPolicy(AthletePolicy):
    name = "G1_Pivot"

    def reset(self, meta: dict[str, Any]) -> None:
        stand = G1StandingHelper(meta).stand_action
        self.swing = []
        for duration, waist, arm in _SWING:
            pose = stand.copy()
            pose[12:15] = waist
            pose[29:36] = arm
            self.swing.extend([pose] * duration)

        # Hold the turn through the follow-through. Unwinding immediately
        # would drive the feet across the circle as the arm decelerates.
        self.finish = stand.copy()
        self.finish[4] = self.finish[10] = -0.017
        self.finish[12] = 1.30
        self.finish[29:36] = (-1.4, -0.4, 0.0, 0.35, 0.3, 0.0, 0.0)
        self.finish[43] = 1.0
        self.step = 0
        self.tilt = 0.0

    @staticmethod
    def _adjust_push(pose: np.ndarray, obs: dict[str, np.ndarray]) -> None:
        # A local linear model fitted to simulated swings predicts the
        # horizontal speed (m/s) one control interval ahead.
        vx, vy, vz = obs["shot_vel"]
        q, dq = obs["joint_pos"], obs["joint_vel"]
        speed = (
            6.863
            + 0.611 * (vx - 8.210)
            + 0.155 * (vy - 2.229)
            - 0.342 * (vz - 2.660)
            + 6.460 * (q[30] + 0.780)
            - 0.277 * (dq[30] - 2.212)
            + 2.958 * (q[32] + 0.127)
            - 4.882 * (q[12] - 1.447)
            - 0.174 * (obs["root_angvel"][2] + 8.619)
        )
        error = 6.93 - speed
        pose[33] = np.clip(pose[33] + 1.32 * error, 0.01, 0.605)
        if error < -0.27:
            pose[29] = min(-0.28, -0.77 - 0.7 * (error + 0.27))

        # Ease the shoulder turn if the ball is tracking too far right.
        # Brake the waist to redirect the arm upward at the end of the pivot.
        pose[31] = np.clip(-0.15 + 0.35 * (1.85 - vy), pose[31], 0.28)
        drive = np.clip(6.0 * (speed - 6.70) + 1.8 * (vy - 2.2), -1.0, 1.0)
        pose[12] -= 0.14 * drive

    def _recover(self, k: int, obs: dict[str, np.ndarray]) -> np.ndarray:
        pose = self.finish.copy()
        if k == 0:
            # Measure pitch in the pelvis frame, which has turned well
            # away from the throwing direction. Use the same correction
            # throughout the step so arm recoil doesn't reverse it.
            w, x, y, z = obs["root_quat"]
            sin_pitch = 2.0 * (w * y - x * z)
            self.tilt = np.clip((0.045 - sin_pitch) / 0.042, -1.25, 1.25)
        if k < 5:
            pose[_RECOVERY_JOINTS] = _CATCH + self.tilt * _TILT_GAIN
            pose[3] = -0.087
        elif k < 10:
            pose[_RECOVERY_JOINTS] = _SETTLE + 0.5 * self.tilt * _TILT_GAIN
            pose[3] = -0.00158 + 0.001355 * self.tilt

        # Brake wrist yaw, then bring it back to neutral progressively.
        if k == 0:
            pose[35] = 1.2
        elif 6 <= k < 18:
            pose[35] = (-0.89, -0.48, -0.21)[(k - 6) // 4]
        return pose

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        k = self.step
        self.step += 1
        if k >= len(self.swing):
            return self._recover(k - len(self.swing), obs)
        pose = self.swing[k].copy()
        if k == len(self.swing) - 1:
            self._adjust_push(pose, obs)
        return pose
