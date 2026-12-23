from __future__ import annotations

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "shot_put"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.thrown = False
        self.follow_roll = -1.1

    def act(self, obs):
        action = self.helper.stand_action.copy()
        t = float(np.asarray(obs["time"]).item())

        # Load the legs and draw the throwing shoulder back.
        if t < 0.405:
            action[[0, 6]] = -0.38
            action[[3, 9]] = 0.76
            action[[4, 10]] = -0.38
        action[12] = -1.10 if t < 0.42 else 0.90
        if t < 0.32:
            action[29:33] = [1.6, -0.35, 0.0, -0.65]
        else:
            action[29:33] = [-3.08, -0.68, 0.0, -0.85]

        # The rotating hand continues to sweep left during separation.
        # Start letting go while the ball still travels slightly rightward.
        if t >= 0.44:
            action[14] = 0.15
            if not self.thrown:
                vx, vy, vz = obs["shot_vel"]
                aligned = vx > 2.8 and vy > -1.6 and vz > 1.65
                crossing = vx > 2.2 and vy > -0.55 and vz > 1.65
                if aligned or crossing or t >= 0.54:
                    self.thrown = True
                    self.follow_roll = float(np.clip(
                        -1.2 - 0.45 * (vy + 0.9), -1.85, -0.65
                    ))
        if self.thrown:
            action[30] = self.follow_roll
            action[43] = 1.0
        return action
