import math

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "Hurdler"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.start = None
        self.velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)

    def act(self, obs):
        action = self.helper.stand_action.copy()
        if not obs["gun_fired"][0]:
            return action

        t = float(obs["time"][0])
        pelvis = obs["pelvis_pos"]
        if self.start is None:
            self.start = t
            self.last_position = pelvis.copy()
        elapsed = t - self.start
        self.velocity = .78*self.velocity + .22*(pelvis-self.last_position)/.02
        self.last_position = pelvis.copy()
        self.angular_velocity = .78*self.angular_velocity + .22*obs["root_angvel"]
        wx, wy, wz = self.angular_velocity
        vx, vy = self.velocity[:2]
        torso = obs["torso_xmat"].reshape(3, 3)
        pitch = math.asin(np.clip(-torso[2, 0], -1, 1))
        roll = math.atan2(torso[2, 1], torso[2, 2])
        yaw = math.atan2(torso[1, 0], torso[0, 0])

        step_time = .205
        speed = min(1.85, .22 + 1.65*elapsed)
        center = np.clip(.27*(vx-speed) + .11*vx + .45*(pitch-.04) + .060*wy, -.12, .38)
        stride = step_time*(speed+.30)
        for i, side in enumerate(("left", "right")):
            j = 6*i
            sign = 1-2*i
            phase = (elapsed/step_time+i) % 2
            if phase < 1.20:
                x = center + (.5-phase/1.20)*stride
                lift = 0.
            else:
                swing = (phase-1.20)/.80
                x = center - .5*math.cos(math.pi*swing)*stride
                near_bar = abs(float(obs["next_hurdle_dist"][0])-.08) < .46
                lift = (.060 + .19*near_bar)*math.sin(math.pi*swing)**1.4
            x += sign*np.clip(-.12*yaw-.018*wz, -.12, .12)
            z = .548-lift-sign*np.clip(.21*roll+.018*wx, -.095, .095)
            knee = 2*math.acos(min(.997, math.hypot(x, z)/.605))
            hip = -math.atan2(x, z)-knee/2
            foot_height = obs[side+"_foot_pos"][2]
            support = max(0., 1.-foot_height/.13)
            hip_pitch = hip-pitch+support*(.75*(pitch-.08)+.05*wy)
            swing_roll = -roll+np.clip(.50*vy+.35*pelvis[1]-.04*sign, -.48, .48)
            stance_roll = obs["joint_pos"][j+1]+np.clip(1.2*roll+.11*wx, -.4, .4)
            hip_roll = swing_roll+(stance_roll-swing_roll)*support
            ankle_pitch = -hip-knee+.90*(pitch-.10)+.06*wy
            action[j:j+6] = [hip_pitch, hip_roll, (.7*yaw+.10*wz)*support,
                             knee, ankle_pitch, -hip_roll-roll]
            action[15+14*i] = 0.
        stand = self.helper.stand_action
        action = stand+min(1., elapsed/.32)*(action-stand)
        return np.clip(action, self.helper.low, self.helper.high)
