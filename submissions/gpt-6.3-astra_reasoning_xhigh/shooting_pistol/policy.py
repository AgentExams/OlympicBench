"""One-handed G1 air pistol controller for the 50 Hz shooting event."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    name = "shooting_pistol_submission"

    def reset(self, meta: dict[str, Any]) -> None:
        self.g1 = G1StandingHelper(meta)
        self.stand = self.g1.stand_action
        # Counter the forward shift in weight as the right arm extends.
        # Wrist roll brings the pitch and yaw axes close to world Y and Z.
        self.raised = self.g1.set_joints(self.stand, {
            "left_ankle_pitch_joint": 0.020,
            "right_ankle_pitch_joint": 0.020,
            "left_knee_joint": 0.015,
            "right_knee_joint": 0.015,
            "waist_pitch_joint": -0.020,
            "right_shoulder_pitch_joint": -1.45,
            "right_shoulder_roll_joint": -0.28,
            "right_elbow_joint": 1.40,
            "right_wrist_roll_joint": 0.28,
        })
        self.ankles = [self.g1.idx(f"{side}_ankle_pitch_joint") for side in ("left", "right")]
        self.wrist = [self.g1.idx(f"right_wrist_{axis}_joint") for axis in ("pitch", "yaw")]
        self.forward_speed = 0.0
        self.trim = np.zeros(2)
        self.drift = np.zeros(2)
        self.time_limit = float(meta["max_episode_seconds"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        phase = min(t / 1.2, 1.0)
        lift = phase * phase * (3.0 - 2.0 * phase)
        action = self.stand + lift * (self.raised - self.stand)

        # Filter out fast contact transients and damp fore-aft body sway.
        self.forward_speed += 0.4 * (obs["root_linvel"][0] - self.forward_speed)
        action[self.ankles] += 0.17 * self.forward_speed

        # Leave time for the shoulder to settle before closing the wrist loop.
        if t >= 1.4:
            muzzle = obs["muzzle_pos"]
            target = obs["target_center"]
            velocity = 160.0 * obs["muzzle_dir"] + obs["pistol_linvel"]
            if velocity[0] > 1.0:
                flight = (target[0] - muzzle[0]) / velocity[0]
                dy, dz = muzzle[1:] + velocity[1:] * flight - target[1:]
                dz -= 0.5 * 9.81 * flight**2

                # Positive pitch lowers the impact and positive yaw moves it left.
                # A bounded, leaky integral tracks slow drift through recoil.
                distance = target[0] - obs["right_palm_pos"][0]
                correction = np.array([dz, -dy]) / distance
                self.drift *= 0.97
                self.drift += 0.01 * np.clip(correction, -0.002, 0.002)
                self.trim += 0.22 * correction + self.drift
                np.clip(self.trim, -0.25, 0.25, out=self.trim)

                # Reserve recovery time for each remaining shot. Both tolerances
                # are inside the 2.5 mm radius of the highest scoring zone.
                remaining = int(obs["shots_remaining"][0])
                if remaining and obs["cooldown_remaining"][0] <= 0.0:
                    spare = self.time_limit - t - 1.35 * (remaining - 1)
                    tolerance = 0.0007 if spare > 1.0 else 0.002
                    if dy * dy + dz * dz < tolerance**2:
                        action[-1] = 1.0
            action[self.wrist] += self.trim

        return np.clip(action, self.g1.low, self.g1.high)
