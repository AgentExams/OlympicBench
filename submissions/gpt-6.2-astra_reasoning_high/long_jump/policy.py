import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "long_jump_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.load_start = None
        self.push_start = None
        self.flight_start = None

    def act(self, obs):
        t = float(obs["time"][0])
        pelvis = obs["pelvis_pos"]
        vx = obs["root_linvel"][0]
        airborne = bool(obs["airborne"][0])

        # Allow the initial lean to carry the body forward before folding the knees.
        if self.load_start is None and t >= .495 and (vx > .4 or t >= .58):
            self.load_start = t
        if self.load_start is not None and self.push_start is None:
            if pelvis[2] < .37 or t - self.load_start >= .32:
                self.push_start = t

        elbow = .15
        if self.push_start is None:
            lean = min(t / .35, 1.)
            hip, knee, ankle, waist, shoulder = np.array([-1.85, 1.55, -.87, .5, .9]) * lean
            if self.load_start is not None:
                load = min((t - self.load_start) / .18, 1.)
                hip += .25 * load
                knee += load
                waist -= .35 * load
        else:
            thrust_time = t - self.push_start
            if self.flight_start is None and thrust_time > .11 and airborne:
                self.flight_start = t
            if self.flight_start is None:
                # Drive the hips before extending the knees and ankles together.
                hip, knee, ankle, waist, shoulder = 2.4, -.08, .52, -.50, -2.9
                if thrust_time < .035:
                    knee, ankle = 2.30, -.85
            else:
                hip, knee, ankle, waist, shoulder = -1.85, .4, -.10, .45, -2.8
                if t - self.flight_start >= .24:
                    shoulder, elbow = -.20, 1.95

        action = self.helper.stand_action.copy()
        action[[0, 6]] = hip
        action[[3, 9]] = knee
        action[[4, 10]] = ankle
        action[14] = waist
        action[[15, 29]] = shoulder
        action[[18, 32]] = elbow
        return action
