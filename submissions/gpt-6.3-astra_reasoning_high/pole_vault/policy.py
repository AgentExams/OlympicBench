"""Pole plant, forward lean, two-foot drive and tucked flight for the G1."""
import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "pole_vault_submission"

    def reset(self, meta):
        self.base = G1StandingHelper(meta).stand_action.copy()
        self.lo, self.hi = meta["action_low"], meta["action_high"]
        self.dt = meta["control_dt"]
        self.start = None

    def act(self, obs):
        tick = round(float(obs["time"][0]) / self.dt)
        u = self.base.copy()

        # Lower the pole and let the first elastic rebound settle before release.
        if tick < 23:
            return u
        u[43] = 1.0

        # Start the countermovement earlier if already tipping forward.
        # Allow some extra time to lean when the initial balance is further back.
        if self.start is None and tick >= 40:
            quat = obs["root_quat"]
            pitch = 2.0 * np.arctan2(quat[2], quat[0])
            lean = pitch + 0.20 * obs["root_linvel"][0]
            if lean > 0.10 or (tick >= 45 and lean > 0.058) or tick >= 53:
                self.start = tick

        phase = 0 if self.start is None else tick - self.start
        if phase < 19:
            depth = phase / 19.0
            hip = -2.24 * depth
            knee = 2.33 * depth
            ankle = -min(0.87, 0.008 * (tick - 22) + 0.72 * depth)
            waist = -0.25 * depth
            arm, elbow = 0.45 * depth, 1.28
        elif phase < 28:
            # Lead with the hips for 40 ms, then extend through both toes.
            hip, waist, elbow = -0.30, -0.5, 1.28
            if phase < 21:
                knee, ankle, arm = 2.33, -0.85, 0.45
            else:
                knee, ankle, arm = -0.08, 0.52, 0.75
        else:
            # Fold the legs, keep the hands clear and stay compact on the mat.
            hip, knee, ankle = -2.49, 2.64, -0.4
            waist, arm, elbow = 0.18, -0.1, 1.35
            u[16], u[30] = 0.48, -0.48

        u[[0, 6]] = hip
        u[[3, 9]] = knee
        u[[4, 10]] = ankle
        u[14] = waist
        u[[15, 29]] = arm
        u[[18, 32]] = elbow
        return np.clip(u, self.lo, self.hi)
