import math
import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "race_walk_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.start = None
        self.speed = np.zeros(2)
        self.rate = np.zeros(3)

    def act(self, obs):
        action = self.helper.stand_action.copy()
        t = obs["time"][0]
        if obs["gun_fired"][0] and self.start is None:
            self.start = t
        elapsed = max(0., t-self.start) if self.start is not None else 0.
        target_speed = min(1.05,elapsed*1.2)
        rotation = obs["torso_xmat"].reshape(3,3)
        roll = math.atan2(rotation[2,1],rotation[2,2])
        pitch = -math.asin(np.clip(rotation[2,0],-1,1))
        heading = math.atan2(rotation[1,0],rotation[0,0])
        self.speed += .17*(obs["root_linvel"][:2]-self.speed)
        vx,vy = self.speed
        y = obs["root_pos"][1]
        self.rate += .18*(np.clip(obs["root_angvel"],-5,5)-self.rate)
        wx,wy,wz = self.rate
        step_time = .23
        phase = elapsed/(2*step_time)
        for i,side in enumerate((1,-1)):
            phase_fraction = (phase+i*.5)%1.
            swing_phase = max(0.,2*phase_fraction-1)
            lift = math.sin(math.pi*swing_phase)**2
            travel = .5 - 2*phase_fraction + 2*(swing_phase-math.sin(2*math.pi*swing_phase)/(2*math.pi))
            # Place the foot farther ahead if the pelvis outruns its target.
            dx = step_time*target_speed*travel + np.clip(.34*(vx-target_speed),-.23,.18)
            dy = np.clip(.22*vy+.10*y,-.18,.18) - side*.055
            dy -= .018*math.cos(phase*2*math.pi)
            # Flex the knee during swing and extend it before the next support phase.
            knee = .13 + min(1.,elapsed/.32)*.53*lift
            j = 6*i
            leg_pitch = math.atan2(dx,.65)
            leg_roll = math.atan2(dy,.65)
            hip_pitch = -leg_pitch - .5*knee
            hip_roll = leg_roll
            hip_pitch += np.clip(.32*(pitch-.18*target_speed)+.025*wy,-.20,.20) - pitch*lift
            hip_roll += np.clip(.45*roll+.025*wx,-.18,.18)-roll*lift
            ankle = leg_pitch-.5*knee - .17*min(1.,elapsed/.25) + np.clip(.64*pitch+.048*wy,-.23,.23)
            ankle_roll = -leg_roll + np.clip(.95*roll+.055*wx,-.24,.24)
            action[j:j+6] = (hip_pitch,hip_roll,.28*heading+.025*wz,knee,ankle,ankle_roll)
            action[15+14*i] = .13 + 1.6*dx
        return np.clip(action,self.helper.low,self.helper.high)
