import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "javelin_throw_submission"

    def reset(self, meta):
        self.home = G1StandingHelper(meta).stand_action.copy()
        self.lo = np.array(meta["action_low"])
        self.hi = np.array(meta["action_high"])
        self.i = 0

    def act(self, obs):
        a = self.home.copy()
        i = self.i

        # Load the legs and draw the throwing arm back. The free arm
        # counterbalances the rotation of the shoulders.
        a[37] = -1.04
        a[29:36] = [1.2, -0.32, 0, 1.67, 0, -1.14, 0]
        a[15] = -0.62
        a[12] = -0.15
        a[14] = -0.24
        for hip in (0, 6):
            a[hip] = -0.34
            a[hip + 3] = 0.7
            a[hip + 4] = -0.558

        # Start the swing before extending the legs and turning the waist.
        if i >= 11:
            a[29] = -3.0
            a[15] = 0.51
        if i >= 15:
            a[12] = 0.44
            a[14] = 0.27
            for hip in (0, 6):
                a[hip] = 0.04
                a[hip + 3] = 0
                a[hip + 4] = 0.1

        # Lead release by two control ticks with the elbow motion.
        if i >= 18:
            a[32] = 0.55
        if i >= 20:
            a[43] = 1
            a[29] = -1.8
            a[30] = -0.4
            a[34] = 1.4
            a[14] = 0
            a[12] = 0

        self.i += 1
        return np.clip(a,self.lo,self.hi)
