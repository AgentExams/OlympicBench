"""50 Hz trajectory tracking for the G1 sprint.

stride.npz holds the launch, acceleration and one step at full speed.
The reference motions were fitted offline by multiple shooting against
running foot paths and simulated dynamics. A time-varying linear quadratic
regulator supplies feedback gains from local linearizations of the motion.
The acceleration sequence blends the gains and targets of successive gaits.
"""

from pathlib import Path

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# Legs, waist, shoulders and elbows. Wrists and fingers hold their stand pose.
_ACTIVE = np.r_[0:19, 29:33]
_POSE_SIZE = 6 + len(_ACTIVE)

# Pose order is pelvis, left leg, right leg, waist, left arm, right arm.
# Reflection swaps limbs and negates lateral translation, roll and yaw.
_SWAP = np.r_[0:6, 12:18, 6:12, 18:21, 25:29, 21:25]
_SIGN = np.array(
    [1, -1, 1, -1, 1, -1]
    + [1, -1, -1, 1, 1, -1] * 2
    + [-1, -1, 1]
    + [1, -1, -1, 1] * 2
)
_STATE_SWAP = np.r_[_SWAP, _SWAP + _POSE_SIZE]
_STATE_SIGN = np.tile(_SIGN, 2)
_JOINT_SWAP = _SWAP[6:] - 6


class SubmittedPolicy(AthletePolicy):
    name = "G1_sprint"

    def reset(self, meta) -> None:
        self.helper = G1StandingHelper(meta)
        self.frame = 0
        with np.load(Path(__file__).with_name("stride.npz"), allow_pickle=False) as data:
            reference = data["reference"].astype(float)
            self.feedback = data["feedback"].astype(float)
            self.step_frames = int(data["step_frames"])
        self.states = reference[:, : 2 * _POSE_SIZE]
        self.targets = reference[:, 2 * _POSE_SIZE :]
        self.launch_frames = len(reference) - self.step_frames

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        action = self.helper.stand_action.copy()
        if not obs["gun_fired"][0]:
            return action

        # Start the trajectory on the first control tick after the gun.
        # Continue alternating steps through the post-finish rollout.
        index = self.frame
        self.frame += 1
        mirror = False
        if index >= self.launch_frames:
            step, phase = divmod(index - self.launch_frames, self.step_frames)
            index = self.launch_frames + phase
            mirror = step % 2 == 1

        # Match the orientation convention used to compute the gains.
        quat = obs["root_quat"]
        state = np.concatenate(
            (
                obs["root_pos"],
                (2.0 if quat[0] >= 0 else -2.0) * quat[1:],
                obs["joint_pos"][_ACTIVE],
                obs["root_linvel"],
                obs["root_angvel"],
                obs["joint_vel"][_ACTIVE],
            )
        )
        if mirror:
            state = state[_STATE_SWAP] * _STATE_SIGN

        # Absolute forward position has zero gain so a step can repeat
        # anywhere along the track. Lateral position tracks the lane center.
        error = state - self.states[index]
        command = self.targets[index] + self.feedback[index] @ error
        if mirror:
            command = command[_JOINT_SWAP] * _SIGN[6:]
        action[_ACTIVE] = command
        return np.clip(action, self.helper.low, self.helper.high)
