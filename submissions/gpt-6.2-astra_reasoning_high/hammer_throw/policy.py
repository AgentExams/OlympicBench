import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "hammer_throw_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.dt = float(meta["control_dt"])
        self.step = 0
        self.released = False

    def act(self, obs):
        t = self.step * self.dt
        self.step += 1
        action = self.helper.stand_action.copy()

        # Raise the hammer, lower the wrist on the backswing, then lift again.
        action[29] = 1.6 if .54 <= t < .82 else -3.05
        action[30] = -.55
        action[32] = -.4
        action[12] = -.65 if t < .66 else .15
        action[14] = .22

        # Select a release from the observed trajectory, allowing margin
        # for the chain to pull on the head during free flight.
        pos = obs["hammer_head_pos"]
        vel = obs["hammer_head_vel"]
        height = max(0., pos[2] - .052)
        flight = (vel[2] + np.sqrt(vel[2]**2 + 19.62 * height)) / 9.81
        x, y = pos[:2] + flight * vel[:2]
        minimum_x = 4.0 if t < .82 else (1.85 if t < 1.20 else 1.12)
        if x > minimum_x and abs(y) < .235 * x:
            self.released = True

        if self.released:
            action[[0, 6]] = -.95
            action[[3, 9]] = 1.9
            action[[4, 10]] = -.68
            action[29] = -.8
            action[-1] = 1.
        return action
