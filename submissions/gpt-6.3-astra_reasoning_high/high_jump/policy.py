"""Two-foot takeoff with a forward tuck over the bar."""

import numpy as np
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "arch"

    def reset(self, meta):
        helper = G1StandingHelper(meta)
        self.stand = helper.stand_action.copy()
        self.lo = np.asarray(meta["action_low"])
        self.hi = np.asarray(meta["action_high"])
        self.start = None
        self.launch = None
        self.lean = []
        self.joints = [
            [helper.idx(f"{side}_{joint}_joint")
             for joint in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch")]
            for side in ("left", "right")
        ]
        self.waist = helper.idx("waist_pitch_joint")

    def act(self, obs) -> np.ndarray:
        t = float(obs["time"][0])
        foot_x = (obs["left_foot_pos"][0] + obs["right_foot_pos"][0]) * 0.5
        lean = obs["root_pos"][0] - foot_x

        # Rock onto the heels. Use the last 80 ms to anticipate the
        # forward shift, so the crouch follows the actual starting pose.
        if self.start is None:
            self.lean.append(lean)
            if t >= 0.179 and len(self.lean) >= 5:
                projected = lean + 1.5 * (lean - self.lean[-5])
                if projected > 0.027 or t >= 0.559:
                    self.start = t

        phase = t - self.start if self.start is not None else -1.0
        if self.launch is None and phase > 0.419:
            # Use the rebound at the bottom of the squat if far enough
            # forward. After the rebound, wait for a little more lean.
            target = 0.085 if phase < 0.43 else 0.106
            distance = obs["bar_x"][0] - foot_x
            if lean >= target + 0.09 * (distance - 0.485) or phase > 0.599:
                self.launch = t

        if self.launch is None:
            c = np.clip(phase / 0.36, 0.0, 1.0)
            pose = (-1.25*c, 1.80*c, -0.22 - 0.65*c, 0.45*c)
            waist = 0.22*c
        elif t - self.launch < 0.139:
            # Extend through both ankles and keep hands behind the hips.
            pose = (0.25, -0.08, 0.52, 0.85)
            waist = -0.2
        else:
            # Fold the knees up and stay compact through the landing.
            pose = (-2.35, 2.25, 0.15, 0.75)
            waist = 0.0

        action = self.stand.copy()
        for indices in self.joints:
            action[indices] = pose
        action[self.waist] = waist
        return np.clip(action, self.lo, self.hi)
