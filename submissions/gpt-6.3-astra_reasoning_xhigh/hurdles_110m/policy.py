"""Feedback control for the scaled G1 hurdles event.

The launch transitions into a 26-frame bound. The repeating phase advances
one third of the spacing between bars. Use a periodic feedback gain but a
course-length reference to allow individual landing and push-off adjustments.
"""
from pathlib import Path

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# Legs, waist, shoulders and elbows, in the SDK's actuator order.
_ACTIVE = np.r_[0:19, 29:33]
_FIRST_APEX = 126
_PERIOD = 26


class SubmittedPolicy(AthletePolicy):
    name = "G1_bounding"

    def reset(self, meta):
        helper = G1StandingHelper(meta)
        self.low = helper.low
        self.high = helper.high
        self.stand = helper.stand_action
        with np.load(Path(__file__).with_name("bounds.npz"), allow_pickle=False) as data:
            self.reference = data["state"]
            self.commands = data["command"]
            self.gains = data["gain"].astype(np.float64)
        self.frame = 0
        self.braking = False

    def act(self, obs) -> np.ndarray:
        if obs["gun_fired"][0] < 0.5:
            return self.stand.copy()

        i = min(self.frame, len(self.commands) - 1)
        self.frame += 1
        k = i if i < _FIRST_APEX else _FIRST_APEX + (i - _FIRST_APEX) % _PERIOD
        # The local orientation coordinates are twice the vector part of
        # the pelvis quaternion, with the same convention as in training.
        measured = np.concatenate((
            obs["root_pos"], 2.0 * obs["root_quat"][1:],
            obs["joint_pos"][_ACTIVE], obs["root_linvel"],
            obs["root_angvel"], obs["joint_vel"][_ACTIVE],
        ))
        error = measured - self.reference[i]
        target = self.stand.copy()
        # When the body tips too far to track, stop driving the jump.
        # Holding measured angles lets actuator damping absorb the motion.
        if np.max(np.abs(error[3:6])) > 0.43 or error[2] < -0.26:
            self.braking = True
        if self.braking:
            target[_ACTIVE] = obs["joint_pos"][_ACTIVE]
        else:
            correction = self.gains[k] @ error
            target[_ACTIVE] = self.commands[i] + np.clip(correction, -0.18, 0.18)
        return np.clip(target, self.low, self.high)
