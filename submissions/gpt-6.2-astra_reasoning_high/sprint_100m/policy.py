import math
import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "Track runner"

    def reset(self, meta):
        self.h = G1StandingHelper(meta)
        self.dt = meta["control_dt"]
        self.lo, self.hi = meta["action_low"], meta["action_high"]
        self.t = 0.
        self.step = -1

    def act(self, obs):
        a = self.h.stand_action.copy()
        if not obs["gun_fired"][0]:
            return a
        x, y, z = obs["root_pos"]
        vx, vy, vz = obs["root_linvel"]
        wx, wy, wz = obs["root_angvel"]
        w, i, j, k = obs["root_quat"]
        pitch = math.asin(np.clip(2*(w*j-i*k), -1., 1.))
        roll = math.atan2(2*(w*i+j*k), 1-2*(i*i+j*j))
        yaw = math.atan2(2*(w*k+i*j), 1-2*(k*k+j*j))
        duration = .24
        n = int((self.t+1e-8)/duration)
        u = np.clip(self.t/duration-n,0,1)
        feet = [obs["left_foot_pos"], obs["right_foot_pos"]]
        stance = n%2
        swing = 1-stance
        if n != self.step:
            self.step = n
            self.start = feet[swing].copy()
        speed = min(1.90, .25+1.6*self.t)
        rotcorr = np.clip(.85*(pitch-.09)+.10*wy,-.42,.42)
        rollcorr = np.clip(.70*roll+.09*wx,-.32,.32)
        for leg, side in [(0,1),(1,-1)]:
            b=6*leg
            if leg == stance:
                dx = feet[leg][0]-x - .045*(speed-vx)
                dy = feet[leg][1]-y-side*.119
                height = .647 + np.clip((.73-z)*.75-.04*vz,-.035,.045)
            else:
                fraction = u*u*(3-2*u)
                landing = vx*duration*.50 + .17*(vx-speed)
                dx = (1-fraction)*(self.start[0]-x)+fraction*(landing+vx*duration*(1-u))
                target_y = side*.104+.19*vy+.08*y
                dy = (1-fraction)*(self.start[1]-y)+fraction*target_y-side*.119
                height = .635 - .105*math.sin(math.pi*u)
            length = math.hypot(dx,height)
            bend = math.acos(np.clip(length/.673,.04,1.))
            hip = -math.atan2(dx,height)-bend-pitch
            knee = 2*bend
            a[b] = hip + (rotcorr if leg == stance else 0.)
            a[b+1] = math.atan2(dy,height)-roll+(rollcorr if leg == stance else 0.)
            a[b+2] = np.clip(-.52*yaw-.065*wz-.17*y-.09*vy,-.32,.32)
            a[b+3] = knee
            a[b+4] = -hip-knee-pitch + (.16*(pitch-.09)+.045*wy if leg==stance else 0.)
            a[b+5] = -a[b+1]-roll
            a[15 if leg==0 else 29] = -.12+.65*dx/.65
        self.t += self.dt
        return np.clip(a,self.lo,self.hi)
