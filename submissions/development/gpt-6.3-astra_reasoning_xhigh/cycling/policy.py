"""Crank-synchronized sprint controller for the G1 track bicycle."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.events.cycling.kinematics import arm_ik_for_grip, leg_ik_for_pedal
from olympics.sdk import AthletePolicy


def _leg_pose(
    phase: float, left: bool, sin_yaw: float, cos_yaw: float
) -> tuple[float, float, float, float]:
    """Estimate hip pitch and outward roll, knee flexion and ankle pitch."""
    hip, knee, ankle = leg_ik_for_pedal(phase, left)
    # The thigh and shank have similar lengths. Project the thigh's share
    # of the knee bend into the sagittal plane as the knee moves outward.
    bend = 0.48 * knee
    hip += bend - math.asin(math.sin(bend) * cos_yaw)
    roll = math.atan(math.tan(bend + 0.11) * sin_yaw)
    return hip, roll, knee, ankle


class SubmittedPolicy(AthletePolicy):
    name = "cycling_submission"

    def reset(self, meta: dict[str, Any]) -> None:
        self.low = np.asarray(meta["action_low"])
        self.high = np.asarray(meta["action_high"])
        self.rest = None
        self.launch_pitch = 0.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        speed = float(obs["bike_linvel"][0])
        roll, pitch, yaw = obs["bike_rpy"]
        if self.rest is None:
            # Keep the starting hand, wrist and ankle roll targets.
            self.rest = obs["joint_pos"].copy()
            self.launch_pitch = 0.8 * abs(roll)
        action = self.rest.copy()

        # Back off when the front wheel rises. A tilted start needs more
        # front tire contact for steering during the first pedal stroke.
        pitch_target = self.launch_pitch if t < 0.60 else -0.014
        pitch_rate = obs["bike_angvel"][1]
        drive = 1.0 + 16.0 * (pitch - pitch_target) + 1.4 * pitch_rate
        drive = min(1.0, max(0.0, drive))

        # Lead the crank slightly to compensate for the 50 Hz control loop.
        # Use hip rotation during acceleration and narrow the stroke at speed.
        phase = float(obs["crank_angle"][0] + 0.014 * obs["crank_vel"][0])
        width = max(0.0, min(1.0, 3.0 * (t - 0.07), (17.5 - speed) / 5.0))
        hip_yaw = 0.30 * width
        sy, cy = math.sin(hip_yaw), math.cos(hip_yaw)

        for i, left, side in ((0, True, 1.0), (6, False, -1.0)):
            hip, lateral, knee, ankle = _leg_pose(phase, left, sy, cy)
            # Bias each position servo along the tangent of the pedal path.
            # The smooth sign change reverses torque at each joint's extremum.
            h0, r0, k0, a0 = _leg_pose(phase - 0.12, left, sy, cy)
            h1, r1, k1, a1 = _leg_pose(phase + 0.12, left, sy, cy)
            flex = math.tanh(40.0 * (k1 - k0))
            action[i] = hip + 0.49 * drive * math.tanh(50.0 * (h1 - h0))
            action[i + 1] = side * (
                lateral + 0.27 * width * drive * math.tanh(105.0 * (r1 - r0))
            )
            action[i + 2] = side * hip_yaw * (1.0 - flex)
            action[i + 3] = knee + 0.65 * drive * flex
            action[i + 4] = ankle + 0.06 * drive * math.tanh(35.0 * (a1 - a0))

        # Positive roll leans right. Steer into the lean to recover, with
        # heading and lane offset setting the lean needed to return to center.
        roll_target = 0.105 * speed * yaw + 0.08 * obs["bike_pos"][1]
        predicted_roll = roll + 0.22 * obs["bike_roll_rate"][0]
        # Lateral acceleration per radian of steering grows with speed squared.
        gain = min(3.9, 46.0 / max(1.0, speed) ** 2)
        steer = min(0.32, max(-0.32, gain * (roll_target - predicted_roll)))

        tuck = 0.10 + 0.42 * min(t / 0.14, 1.0)
        action[14] = tuck
        for j, left in ((15, True), (29, False)):
            action[j], action[j + 1], action[j + 3] = arm_ik_for_grip(steer, tuck, left)

        return np.clip(action, self.low, self.high)
