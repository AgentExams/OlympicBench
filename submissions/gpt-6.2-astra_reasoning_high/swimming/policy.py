"""Flutter kick with paired arm pulls and lateral position feedback."""
import math

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "Freestyle"

    def reset(self, meta):
        self.helper = G1StandingHelper(meta)

    def act(self, obs):
        t = float(np.asarray(obs["time"]).item())
        action = self.helper.stand_action.copy()
        kick = 2 * math.pi * 2.4 * t
        pull = 2 * math.pi * 1.35 * t
        for i, side in enumerate(("left", "right")):
            phase = kick + i * math.pi
            sign = 1 - 2 * i
            for joint, target in (
                ("hip_pitch", -0.38 + 1.25 * math.sin(phase)),
                ("knee", 0.54 + 0.53 * math.sin(phase - 1.65)),
                ("ankle_pitch", 0.30),
                ("shoulder_pitch", -1.35 - 1.65 * math.cos(pull)),
                ("shoulder_roll", sign * (0.96 - 0.88 * math.sin(pull))),
                ("elbow", 0.62 - 0.45 * math.sin(pull)),
            ):
                action[self.helper.idx(f"{side}_{joint}_joint")] = target
        y = float(obs["root_pos"][1])
        vy = float(obs["root_linvel"][1])
        action[self.helper.idx("waist_roll_joint")] = np.clip(
            0.6 * y + 0.65 * vy, -0.48, 0.48
        )
        return action
