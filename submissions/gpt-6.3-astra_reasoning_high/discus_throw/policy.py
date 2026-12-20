from __future__ import annotations

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "discus_throw_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.step = 0
        self.released = False

    def act(self, obs) -> np.ndarray:
        a = self.helper.stand_action.copy()
        k = self.step
        self.step += 1

        # Start the shoulder swing first, then drive the elbow and wrist together.
        a[29:36] = [
            2.4 if k < 22 else -3.08,
            -0.39 if k < 35 else -0.70,
            0.0 if k < 35 else -0.53,
            1.72 if k < 33 else -1.0,
            0.0,
            1.6 if k < 33 else -1.6,
            0.0,
        ]

        # Shift weight using both ankles and the free arm. Turn through release.
        a[4] = a[10] = -0.14 if k < 25 else (0.0 if k < 32 else 0.5)
        a[15] = 1.35 if k < 25 else -2.6
        if k >= 34:
            a[12] = 0.95
            if k < 41:
                a[13:15] = [-0.45, -0.18]

        # The last 20 ms of the upswing add considerable lateral velocity.
        # Release a tick earlier if the swing is ahead or already drifting left.
        if k == 36:
            vx, vy, vz = obs['discus_vel']
            self.released = vx > 7.5 and abs(vy) < 0.23 * vx and (
                vz > 0.50 * vx or (vy > 0.65 and vz > 1.6)
            )
        if k >= 37:
            self.released = True
        a[43] = float(self.released)
        return a
