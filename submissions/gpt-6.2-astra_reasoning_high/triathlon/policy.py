"""Full-body triathlon controller."""
from math import sin, cos, pi
import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "triathlon_sprint"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)

    def act(self, obs):
        a = self.helper.stand_action.copy()
        stage = int(np.argmax(obs["stage"]))
        t = float(obs["stage_time"][0])
        if stage == 2:
            return self.run(obs, t, a)
        for side, sign in (("left",1),("right",-1)):
            if stage == 0:
                sp = 2*pi*t*1.75
                kp = 2*pi*t*2.0
                vals = {"shoulder_pitch":-1.1+2.0*sin(sp), "shoulder_roll":sign*(0.96-0.95*cos(sp)),
                        "elbow":0.65-0.6*cos(sp), "hip_pitch":1.2*sin(kp),
                        "knee":1.0+0.95*cos(kp),"ankle_pitch":0.45}
            elif stage == 1:
                roll,yaw,speed = obs["bike_state"]
                rate = obs["bike_roll_rate"][0]
                turn = np.clip((2.3*roll+0.44*rate-0.40*yaw-0.10*obs["bike_pos"][1])*min(1.0,(2.8/max(1,speed))**1.8),-0.7,0.7)
                crank = obs["crank_angle"][0] + 1.25 + (0 if sign==1 else pi)
                x = 0.22+0.118*cos(crank-0.2)
                d = 0.35+0.118*sin(crank-0.2)
                knee = 2*np.arccos(np.clip(np.hypot(x,d)/0.60,0,1))
                hip = -np.arctan2(x,d)-knee/2
                vals = {"hip_pitch":hip,"knee":knee,"ankle_pitch":-hip-knee-0.2,
                        "shoulder_pitch":-0.48-sign*turn,"shoulder_roll":sign*0.12,
                        "shoulder_yaw":sign*0.03,"elbow":0.24}
                a[self.helper.idx("waist_pitch_joint")] = 0.15
            for key, val in vals.items():
                a[self.helper.idx(side+"_"+key+"_joint")] = val
        return a

    def run(self, obs, t, a):
        ramp = min(1.0,t/0.90)
        gait = np.clip((t-1.2)/0.6,0,1)
        for side, sign in (("left",1),("right",-1)):
            u = 2*pi*1.45*max(0,t-1.2) + (0 if sign==1 else pi)
            lean = 1.95*ramp
            knee = 0.2 + 0.65*ramp + 0.60*max(0,cos(u))*gait
            hip = -knee/2 - lean + 0.02*ramp - 0.36*sin(u)*gait
            vals = {"hip_pitch":hip, "knee":knee, "ankle_pitch":-knee-hip-lean,
                    "hip_roll":sign*0.36, "ankle_roll":-sign*0.36,
                    "shoulder_pitch":-2.38*ramp+0.37*sin(u)*gait,
                    "shoulder_roll":sign*0.70,"elbow":0.72+0.2*max(0,-cos(u))*gait}
            for key, val in vals.items():
                a[self.helper.idx(side+"_"+key+"_joint")] = val
        return a
