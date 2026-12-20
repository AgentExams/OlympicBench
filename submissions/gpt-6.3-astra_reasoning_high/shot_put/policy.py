"""Right-handed shot put with a backswing, hip drive and timed elbow flexion."""

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "shot_put_submission"

    def reset(self, meta) -> None:
        stand = G1StandingHelper(meta).stand_action
        self.base = np.zeros(meta["action_dim"], dtype=np.float64)
        self.base[:len(stand)] = stand
        self.lo = np.asarray(meta["action_low"])
        self.hi = np.asarray(meta["action_high"])
        self.i = 0
        self.drive = 0.12
        self.released = False

    def act(self, obs) -> np.ndarray:
        i = self.i
        self.i += 1
        a = self.base.copy()
        vx, vy, vz = obs["shot_vel"]

        # At 50 Hz, reverse the shoulder after 0.38 s. Keep the arm
        # long until it clears the hip, then accelerate the forearm.
        a[29:33] = [2.28 if i < 19 else -3.08, -0.34, 0.0, 1.60]
        if 6 <= i < 30:
            a[4] = a[10] = -0.14

        # Adjust the split between hip targets for heading drift during
        # the windup. The pelvis counter-rotates as the waist turns.
        if i == 22:
            w, x, y, z = obs["root_quat"]
            yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
            self.drive = 0.12 - np.clip(0.24*(yaw + 0.166), -0.055, 0.055)
        if 22 <= i < 35:
            a[0], a[6] = -self.drive, self.drive
        if i >= 30:
            a[12] = 1.45
        if i >= 35:
            a[32] = 0.65

        # Lateral speed naturally rises through zero in the follow-through.
        # Steer toward that arc while the shoulder still has leverage.
        if 34 <= i <= 36:
            target_vy = (-2.90, -2.54, -1.73)[i - 34]
            a[30] += np.clip(0.085*(target_vy - vy), -0.14, 0.11)

        # Release on the rising part of the swing, allowing for continued
        # acceleration as the ball leaves the hand.
        if i >= 36 and ((vx > 2.0 and vz > 0.38*vx) or i >= 39):
            self.released = True
        a[43] = float(self.released)

        # Pull both legs in during the follow-through.
        if i >= 40:
            a[0] = a[6] = -0.46
            a[3] = a[9] = 0.95
            a[4] = a[10] = -0.48
        return np.clip(a, self.lo, self.hi)
