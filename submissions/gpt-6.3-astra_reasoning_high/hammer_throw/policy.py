import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "hammer_throw_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.low = np.array(meta['action_low'])
        self.high = np.array(meta['action_high'])
        self.dt = float(meta['control_dt'])
        self.last_head = None
        self.released = False

    def act(self, obs) -> np.ndarray:
        a = self.helper.stand_action.copy()
        t = float(obs['time'].item())
        # Wind up with the right arm extended, then lead the pull with the waist.
        if t < .36:
            a[12] = -.85
            a[29:33] = [1.35, -.85, 0., 1.55]
        else:
            a[12] = 2.4
            a[29:33] = [-2.85, -2.1, 0., 1.55]
            # Counterrotate the hips and use the left arm to steer the torso.
            if t >= .46:
                a[2] = a[8] = -.8
                a[15] = -2.4
            if t >= .54:
                a[13:15] = [-.4, -.42]

        # Use displacement over a full control interval to smooth chain vibration.
        # The head keeps turning left briefly as the released handle follows it.
        head = obs['hammer_head_pos']
        if not self.released and self.last_head is not None and t >= .62:
            vx, vy, vz = (head - self.last_head) / self.dt
            aligned = vy >= -.06 * vx
            rising = vx > 3.5 and vz > .7
            self.released = (rising and aligned) or t >= .78
        self.last_head = head.copy()
        a[43] = float(self.released)
        return np.clip(a, self.low, self.high)
