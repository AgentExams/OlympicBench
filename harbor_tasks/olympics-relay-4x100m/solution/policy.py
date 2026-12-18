"""Two-arm coordination on the public running gait."""

import numpy as np

from olympics.events.relay_4x100m.gait import RunningGait


class ReferencePolicy(RunningGait):
    name = "relay_reference_v2"

    def act(self, obs):
        action = super().act(obs)
        if not obs["gun_fired"][0]:
            return action
        x = float(obs["pelvis_pos"][0])
        stage = int(obs["stage"][0])
        # Blend out the normal arm swing before each exchange.
        if stage == 0 or (stage == 1 and x < 5.0):
            w = max(0.0, min(1.0, (float(obs["in_pos"][0]) - x + 1.35) / 0.70))
            if stage == 0:
                self.catch_t = float(obs["time"][0])
            else:
                w = max(0.0, 1.0 - (float(obs["time"][0]) - self.catch_t) / 0.14)
            shoulder, elbow = 0.60, 1.43
        elif stage == 1:
            self.pass_t = float(obs["time"][0])
            w = max(0.0, min(1.0, (x - 11.0) / 1.0))
            shoulder, elbow = -0.29, 0.78
        else:
            w = max(0.0, 1.0 - (float(obs["time"][0]) - self.pass_t) / 0.26)
            shoulder, elbow = -0.29, 0.78
        for joint, val in (("left_shoulder_pitch_joint", shoulder), ("left_elbow_joint", elbow)):
            left = self.helper.idx(joint)
            right = self.helper.idx(joint.replace("left", "right"))
            diff = w * 0.95 * (val - action[left])
            action[left] += diff
            action[right] -= diff * (0.55 if x < 5 else 0.80)
        action[43] = float(stage == 0 or (stage == 1 and obs["hold_s"][0] < 0.0399))
        action[44] = float(stage == 1 and x >= 9.8)
        return np.clip(action, self.helper.low, self.helper.high)


SubmittedPolicy = ReferencePolicy
