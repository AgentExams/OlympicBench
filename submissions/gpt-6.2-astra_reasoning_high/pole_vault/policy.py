"""Pole plant followed by a countermovement jump and compact airborne tuck."""

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "vault"

    def reset(self, meta):
        self.stand = G1StandingHelper(meta).stand_action.copy()
        self.low = np.asarray(meta["action_low"])
        self.high = np.asarray(meta["action_high"])
        self.plant = None
        self.crouch = None
        self.launch = None

    def act(self, obs):
        t = float(obs["time"][0])
        x = float(obs["root_pos"][0])
        a = self.stand.copy()

        if self.plant is None and obs["pole_planted"][0]:
            self.plant = t

        # Wait for the athlete's weight to move over the toes.
        support_x = obs["left_foot_pos"][0]
        if self.plant is not None and self.crouch is None:
            if x - support_x > 0.10 or t > 1.55:
                self.crouch = t

        if self.crouch is not None and self.launch is None:
            elapsed = t - self.crouch
            if elapsed > 0.37:
                self.launch = t

        if self.launch is None:
            r = 0.0 if self.crouch is None else min(1.0, (t-self.crouch+0.02)/0.29)
            hip, knee = -1.48*r, 2.52*r
            ankle = -0.86 * min(t/0.1, 1.0)
            a[14] = 0.48*r
            shoulder, elbow = 0.10, 1.28
            a[43] = float(self.plant is not None and t-self.plant > 0.27)
        else:
            a[43] = 1.0
            shoulder, elbow = -1.90, 0.35
            if t-self.launch < 0.16:
                hip, knee, ankle = 0.35, -0.08, 0.52
            else:
                hip, knee, ankle = -1.9, 2.35, 0.2
                if x > -0.3:
                    shoulder, elbow = -0.05, 2.0

        for base in (0, 6):
            a[base] = hip
            a[base+3] = knee
            a[base+4] = ankle
        for base in (15, 29):
            a[base] = shoulder
            a[base+3] = elbow
        return np.clip(a, self.low, self.high)
