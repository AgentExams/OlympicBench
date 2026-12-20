"""Symmetric standing jump with a posture-triggered arm swing."""

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "long_jump_submission"

    def reset(self, meta):
        self.stand = G1StandingHelper(meta).stand_action.copy()
        self.low = np.asarray(meta["action_low"])
        self.high = np.asarray(meta["action_high"])
        self.step = 0
        self.swing = None

    def act(self, obs):
        i = self.step
        self.step += 1
        action = self.stand.copy()

        # Wait for the weight transfer. Start the swing a little earlier
        # if the pelvis is already moving quickly toward the pit.
        if self.swing is None:
            qw, qx, qy, qz = obs["root_quat"]
            pitch = np.arctan2(2 * (qw*qy - qx*qz), 1 - 2 * (qx*qx + qy*qy))
            speed = obs["root_linvel"][0]
            if i >= 16 and pitch + 0.09 * (speed - 0.61) >= 0.76:
                self.swing = i

        if self.swing is None:
            # Lower smoothly. If the forward rock stalls, straighten
            # the knees slightly and bring the arms closer to the body.
            load = min(1.0, (i + 1) / 16)
            hip, knee, ankle, waist, shoulder = load * np.array(
                [-1.34, 1.79, -0.87, 0.42, 0.62]
            )
            if i >= 25:
                assist = np.clip((0.38 - pitch - 0.1 * speed) * 5, 0, 1)
                knee -= 0.20 * assist
                shoulder -= 0.42 * assist
        else:
            phase = i - self.swing
            if phase < 3:
                # Swing both arms while keeping the legs loaded.
                hip, knee, ankle, waist, shoulder = -1.34, 1.79, -0.87, 0.42, -1.65
            elif phase < 5:
                # Lead with the hips and ankles, then extend both knees.
                knee = 1.76 if phase == 3 else 1.10
                hip, ankle, waist, shoulder = 0.30, 0.52, -0.40, -1.80
            elif phase < 10:
                hip, knee, ankle, waist, shoulder = 0.45, -0.08, 0.52, -0.40, -1.90
            else:
                # Fold the legs and sweep the arms back through landing.
                hip, knee, ankle, waist, shoulder = -1.50, 1.95, -0.25, 0.45, 0.50

        action[[0, 6]] = hip
        action[[3, 9]] = knee
        action[[4, 10]] = ankle
        action[14] = waist
        action[[15, 29]] = shoulder
        return np.clip(action, self.low, self.high)
