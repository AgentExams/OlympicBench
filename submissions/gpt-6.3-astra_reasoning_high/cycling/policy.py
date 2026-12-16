"""Crank-synchronized cycling with speed-dependent balance control."""

import numpy as np
from olympics.sdk import AthletePolicy


class SubmittedPolicy(AthletePolicy):
    name = "cycling_submission"

    def reset(self, meta):
        self.low = meta["action_low"]
        self.high = meta["action_high"]
        self.step = 0

    def act(self, obs) -> np.ndarray:
        q = obs["joint_pos"]
        if self.step == 0:
            self.mounted = q.copy()
        target = self.mounted.copy()

        roll, pitch, yaw = obs["bike_rpy"]
        roll_rate = obs["bike_roll_rate"][0]
        speed = obs["bike_linvel"][0]
        lateral = obs["bike_pos"][1]

        # Ease into full effort and back off if the front wheel starts lifting.
        drive = np.clip((self.step - 9) / 10, 0, 1)
        scale = 1.0
        if self.step < 18:
            lift = max(0.0, -pitch - 0.005 - 0.06 * obs["bike_angvel"][1])
            scale = 1.035 - min(0.26, 6 * lift)

        # Lead the crank by about half a control interval. Hip and knee
        # motion reverse at different angles along the pedal circle.
        phase = obs["crank_angle"][0] + 0.011 * obs["crank_vel"][0]
        for j, side in ((0, 1), (6, -1)):
            hip = side * np.sin(1.90 - phase)
            knee = side * np.sin(phase - 1.16)
            target[j] = q[j] + (0.159 + 0.44 * drive) * scale * np.tanh(9 * hip)
            target[j + 3] = q[j + 3] + (0.23 + 0.57 * drive) * scale * np.tanh(9 * knee)
            target[j + 4] = -0.33

        # Fold the elbows as the torso moves forward over the bars.
        tuck = min(1.0, self.step / 17)
        target[14] += 0.42 * tuck
        target[[15, 29]] += 0.04 * tuck
        target[[18, 32]] -= 0.72 * tuck

        # Steer into a fall. Countersteer for heading and lane corrections.
        # Lateral acceleration per unit steering grows with speed squared.
        balance = -39 * roll - min(6.6, 4.2 + speed) * roll_rate
        correction = balance + max(7, 3.2 * speed) * yaw + 3.1 * lateral
        steer = np.clip(correction / max(8, speed * speed), -0.32, 0.32)
        target[12] = steer * 0.6
        target[15] += steer * 0.55
        target[29] -= steer * 0.55

        self.step += 1
        return np.clip(target, self.low, self.high)
