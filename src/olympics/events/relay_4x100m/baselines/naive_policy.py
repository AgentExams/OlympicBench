"""A slower running gait with fixed arm targets and a distance-based call."""

import numpy as np

from olympics.events.relay_4x100m.gait import RunningGait


class NaivePolicy(RunningGait):
    name = "relay_4x100m_naive"
    target_speed = 2.6
    push_distance = 0.85 * RunningGait.push_distance

    def act(self, obs):
        action = super().act(obs)
        if not obs["gun_fired"][0]:
            return action

        x = float(obs["pelvis_pos"][0])
        stage = int(obs["stage"][0])
        if stage == 0:
            distance = x - obs["in_pos"][0]
            weight = np.clip((1.25 - distance) / 0.65, 0.0, 1.0)
            shoulder, elbow = 0.58, 1.42
        elif stage == 1:
            weight = np.clip(x - 10.85, 0.0, 1.0)
            shoulder, elbow = -0.3, 0.82
        else:
            return action

        for joint, target in (("shoulder_pitch", shoulder), ("elbow", elbow)):
            left = self.helper.idx(f"left_{joint}_joint")
            right = self.helper.idx(f"right_{joint}_joint")
            change = weight * (target - action[left])
            action[left] += change
            action[right] -= 0.4 * change
        action[43] = float(stage == 0 or obs["hold_s"][0] < 0.04)
        action[44] = float(stage == 1 and x >= 10.6)
        return np.clip(action, self.helper.low, self.helper.high)
