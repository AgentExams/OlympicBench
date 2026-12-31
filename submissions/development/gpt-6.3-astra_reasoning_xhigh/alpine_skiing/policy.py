"""Spatial trajectory tracking for the G1 slalom skier."""

from math import cos, pi, sin
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# Anticipate each turn with a ramp in edge angle. The knots are distances
# along the course in metres, so changes in glide don't shift the timing.
_TURN_S = np.array([
    0, 0.5, 3, 4.9, 7.2, 8.4, 11.8, 14.7, 16.9,
    19.8, 22.2, 25.2, 27.9, 30.2, 33.2, 36.2,
])
_EDGE = np.array([
    0, 0.126, 0.11, 0, -0.19, -0.19, 0, 0.215, 0.21,
    0, -0.266, -0.266, 0, 0.29, 0.29, 0,
])


def _clip(x: float, low: float, high: float) -> float:
    return min(high, max(low, x))


def _line(s: float) -> tuple[float, float]:
    """Desired lateral position and derivative with respect to distance."""
    # Enter from the middle, then put each apex just before its gate.
    amplitude = 0.35
    first_apex = 7.6
    # Allow extra clearance on entry while the skis are still almost flat.
    entry = 0.44
    if s < first_apex:
        k = pi / first_apex
        return (
            0.5 * entry * (1 - cos(k * s)),
            0.5 * entry * k * sin(k * s),
        )

    # The fifth gate and finish can both be taken on the last tangent.
    k = pi / 8.0
    exit_s = first_apex + 3.5 * 8.0
    if s >= exit_s:
        return amplitude * k * (s - exit_s), amplitude * k
    phase = k * (s - first_apex)
    if phase < pi:
        radius = 0.5 * (amplitude + entry)
        return radius * (1 + cos(phase)) - amplitude, -radius * k * sin(phase)
    return amplitude * cos(phase), -amplitude * k * sin(phase)


class SubmittedPolicy(AthletePolicy):
    name = "parallel_carve"

    def reset(self, meta: dict[str, Any]) -> None:
        self.stance = G1StandingHelper(meta).stand_action
        self.hz = 1.0 / float(meta["control_dt"])
        self.speed = 0.0
        self.previous_y = None
        self.correction = 0.0
        self.pitch_sine = 0.0
        self.ankle_trim = 0.0

    def _steer(self, s: float, y: float, v: float) -> float:
        target_y, gradient = _line(s)
        if self.previous_y is not None:
            # The speed floor avoids amplifying noise while starting.
            vy = (y - self.previous_y) * self.hz
            error = 0.58 * (target_y - y) + 2.45 * (gradient - vy / max(v, 1.5))
            self.correction += 0.24 * (error - self.correction)
        self.previous_y = y

        edge = float(np.interp(s, _TURN_S, _EDGE))
        fade = _clip(min((s - 0.25) * 1.5, (40 - s) * 0.35), 0, 1)
        edge += fade * _clip(self.correction, -0.16, 0.16)

        # At high speed the snow's lateral force saturates. Begin the
        # last reversal earlier to leave room to traverse to gate five.
        if 24.7 < s < 32.5:
            lead = np.interp(s, [24.7, 27.3, 29.5, 32.5], [0, 0.064, 0.053, 0])
            edge += lead * _clip((self.speed - 6.95) * 0.85, 0, 1.2)
        return _clip(edge, -0.35, 0.35)

    def _balance(self, quat: np.ndarray, slope: float, tuck: float) -> float:
        # Negative projection of the pelvis forward axis onto the snow
        # normal gives sin(pitch) in the piste frame, even while turning.
        w, x, y, z = quat
        pitch_sine = (
            -sin(slope) * (1 - 2 * (y * y + z * z))
            - cos(slope) * 2 * (x * z - w * y)
        )
        rate = (pitch_sine - self.pitch_sine) * self.hz
        self.pitch_sine = pitch_sine
        trim = 0.01 + 0.42 * (pitch_sine - 0.82 * tuck) + 0.065 * rate
        self.ankle_trim += 0.40 * (_clip(trim, -0.10, 0.10) - self.ankle_trim)
        return self.ankle_trim

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        s, y, _ = obs["slope_pos"]
        v = obs["slope_vel"][0]
        self.speed += 0.25 * (v - self.speed)

        # Weight the pelvis and boots to estimate the lateral motion of
        # the centre of mass while the legs swing across the body.
        feet_y = 0.5 * (obs["left_foot_pos"][1] + obs["right_foot_pos"][1])
        edge = self._steer(s, y + 0.165 * (feet_y - y), v)

        action = self.stance.copy()
        # As the carving load grows, shift more of the roll into the hips
        # to move the body inside the turn. Keep the two skis parallel.
        hip_share = _clip(0.034 * self.speed**2, 0.39, 1.05)
        action[1] = action[7] = -edge * hip_share
        action[5] = action[11] = -edge * (1 - hip_share)

        # Fold into a racing tuck, keeping the poles trailing behind.
        tuck = _clip((s - 0.1) / 4.4, 0, 1)
        trim = self._balance(obs["root_quat"], obs["slope_angle"][0], tuck)
        action[0] = action[6] = -1.04 * tuck
        action[4] = action[10] = 0.22 * tuck + trim
        action[14] = 0.47 * tuck
        action[20] = action[34] = -1.36 * tuck
        return action
