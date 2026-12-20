import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "high_jump_submission"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)
        self.launch_time = None

    def act(self, obs):
        t = float(obs["time"][0])
        action = self.helper.stand_action.copy()
        feet = (obs["left_foot_pos"] + obs["right_foot_pos"]) * 0.5
        forward = obs["root_pos"][0] - feet[0]
        speed = obs["root_linvel"][0]
        distance = float(obs["bar_x"][0] - feet[0])
        # A more distant bar calls for a little more forward lean at takeoff.
        lean = np.clip(0.064 + 0.15 * (distance - 0.50), 0.048, 0.085)
        ready = forward + 0.025 * (speed - 0.50) >= lean
        if self.launch_time is None and t >= 0.66 and (ready or t >= 1.05):
            self.launch_time = t

        if self.launch_time is None:
            squat = np.clip((t - 0.16) / 0.46, 0.0, 1.0)
            hip = -1.65 * squat
            knee = 2.05 * squat
            ankle = max(-0.87, -0.18 * min(t / 0.12, 1.0) - 0.74 * squat)
            shoulder = 0.70 * squat
            waist = 0.30 * squat - 0.80 * np.clip((t - 0.59) / 0.14, 0.0, 1.0)
        elif t - self.launch_time < 0.139:
            # Extend through the toes while straightening the torso.
            hip, knee, ankle = 0.38, -0.08, 0.52
            shoulder, waist = 0.45, -0.50
        else:
            # Fold both legs and keep the hands close through the rotation.
            hip, knee, ankle = -1.35, 2.60, -0.40
            shoulder, waist = -0.45, -0.45

        action[[0, 6]] = hip
        action[[3, 9]] = knee
        action[[4, 10]] = ankle
        action[14] = waist
        action[[15, 29]] = shoulder
        action[[16, 30]] = [0.95, -0.95]
        action[[18, 32]] = 2.06
        return action
