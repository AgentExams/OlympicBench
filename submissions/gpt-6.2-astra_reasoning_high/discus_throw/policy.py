import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "discus_throw_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.sent = False
        self.snap = False

    def act(self, obs):
        a = self.helper.stand_action.copy()
        t = float(obs["time"][0])
        a[[4, 10]] = -.16
        a[14] = .32
        a[34] = .9
        if t < .46:
            a[29:33] = [2.1, -.35, 0, 1.9]
            a[15:19] = [1.7, .35, 0, 1.9]
            a[12] = -.28
        else:
            if obs["discus_vel"][0] > 2 and obs["discus_vel"][2] < -1:
                self.snap = True
            a[29:33] = [-3.08, -.35, 0, -1.04 if self.snap else 1.9]
            a[15:19] = [-2.7, .35, 0, 1.5]
            a[12] = -.28
            if self.snap:
                a[34] = -1.55
                a[12:15] = [.30, -.46, -.50]
        p = obs["discus_pos"]
        v = obs["discus_vel"]
        if self.snap and v[0] > 3:
            # Estimate where the current throw would land while the arm rises.
            flight_time = (v[2] + np.sqrt(v[2]**2 + 19.62 * max(p[2], 0))) / 9.81
            x, y = p[:2] + flight_time * v[:2]
            if abs(y) < .285 * x and (x > 7.15 or v[2] > .64 * v[0]):
                self.sent = True
            elif .15 * x < y < .285 * x and v[2] > .38 * v[0]:
                self.sent = True
        if t >= .90:
            self.sent = True
        a[43] = float(self.sent)
        return a
