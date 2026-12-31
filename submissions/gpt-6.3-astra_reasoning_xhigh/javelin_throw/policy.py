"""G1 javelin throw with a leg drive and attitude feedback on landing."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# Joint position targets in radians, optimized offline at 50 Hz. Each row
# of the arm swing runs alongside the corresponding row of the leg drive.
# The last row drives the hand up and forward just before the grip opens.
#
# Waist yaw, roll, pitch | right shoulder pitch, roll, yaw | elbow |
# wrist roll, pitch, yaw
_UPPER = np.r_[12:15, 29:36]
_WINDUP = np.array([0.35, 0.05, 0.12, 1.64, -0.41, 0.0, 1.6, 0.35, -1.57, 0.0])
_SWING = np.array([
    [-0.9450358,  0.2758619,  0.0593631,  0.3958142,  0.9735501,  0.8954006,  1.1660045, -0.4669925, -1.5437923,  0.6078830],
    [-0.9829684,  0.4522545,  0.5175552, -0.0875791, -0.1338938,  1.3575954,  1.3773368,  0.3822438, -1.6050452,  0.1750187],
    [-0.0726520,  0.4989348,  0.4746615, -0.8170692, -0.3574503,  0.7346310,  2.0292091,  1.3296742, -1.5912718, -0.5111348],
    [ 0.0833557,  0.5153037,  0.5002915, -0.5569017, -0.2937012,  0.2899574,  2.0071585,  1.9054945, -1.5875038, -0.1787754],
    [ 0.4392431,  0.5180074,  0.5146280,  0.0451218, -0.1146266,  0.3051051,  2.0906375,  1.5112646, -0.7986205,  0.4922952],
    [ 0.4176121, -0.4891477,  0.4115366, -0.8272378,  0.1763996, -0.4857461,  2.0880203,  1.9148663, -0.8418359,  0.7120698],
    [ 1.5398987, -0.5119457,  0.5167329, -1.2127296, -0.4502618, -0.8215592,  2.0836812,  1.3909701, -0.7250484,  0.5981151],
    [ 1.4002197, -0.5185421,  0.4921665, -1.7241518, -0.8649129,  0.4467793,  1.7271587,  0.1070025, -0.2412572,  1.1270703],
    [ 0.2412560, -0.5190355,  0.2977338, -2.2517154, -1.4628005,  1.3793582, -0.5749243, -0.8394461, -0.0333984,  1.3200225],
    [-0.0914596, -0.4647285,  0.2799549, -2.2587993, -0.7660794,  0.3322482, -0.6419380, -0.7045472,  0.1626719,  1.1337416],
])

# Hip pitch, hip roll, knee, ankle pitch for the left and then right leg.
_LEGS = [0, 1, 3, 4, 6, 7, 9, 10]
_DRIVE = np.array([
    [-0.6404708, -0.0092126,  1.0977293, -0.8297556, -0.5579115,  0.0470970,  1.1619127, -0.8604503],
    [-0.6984283, -0.0207283,  1.1043208, -0.7888208, -0.5428668,  0.0032903,  1.3125977, -0.8101613],
    [-0.7715185, -0.0362995,  1.1149267, -0.8201677, -0.5841856, -0.0078683,  1.2650838, -0.8694607],
    [-0.7741999, -0.0404183,  1.2286972, -0.8297446, -0.6479271,  0.0297546,  1.1292723, -0.8103993],
    [-0.8084671, -0.0170421,  1.0413262, -0.6954867, -0.6192210,  0.0510070,  1.1495644, -0.5937535],
    [-0.5111387,  0.0129433,  0.6343192, -0.1811073, -0.4742913,  0.0538090,  0.7148457, -0.3120849],
    [-0.1570140,  0.0431699,  0.7204898,  0.0146467, -0.3038180,  0.0334951,  0.6080073, -0.2796945],
    [-0.0212440,  0.0577317,  0.4309112,  0.0989542, -0.1000148,  0.0095906,  0.2048451, -0.0696363],
    [-0.0359321,  0.0524197,  0.3220330,  0.1082712, -0.1058130,  0.0130806,  0.2284543, -0.0796313],
    [-0.0215620, -0.0178883,  0.0168524,  0.1436524, -0.0772050, -0.0042795,  0.1129220, -0.0581173],
])

# Follow-through targets. Each leg also uses ankle roll for lateral balance.
_TUCK = np.array([-0.7377746, -0.3175487, 0.7692326, -0.5513798, -0.0743562])
_LAND = np.array([-0.6369803, -0.1276741, 0.3114141, 0.1386053, -0.2012159])
_REACH = np.array([0.3175556, 0.388081, 0.5804824, -2.3724033, -0.7395258, 0.6466321, 0.81, 0.0, 0.85, 0.6])
_BRACE_LEG = np.array([0.1602019, 0.0415302, 0.0044594, -0.0241214, 0.1871683])
_BRACE_WAIST = np.array([0.2576406, 0.0732469, 0.083856])


def _ease(t: np.ndarray) -> np.ndarray:
    """Smoothly interpolate from zero to one with stationary endpoints."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))


class SubmittedPolicy(AthletePolicy):
    name = "g1_javelin"

    def reset(self, meta: dict[str, Any]) -> None:
        helper = G1StandingHelper(meta)
        self.dt = float(meta["control_dt"])
        self.hip_adjustment = 0.0
        stand = helper.stand_action

        # Load both legs and draw back the throwing arm over one second.
        # Hold for 24 frames so the small initial joint errors can settle.
        windup, hold = 50, 24
        start = windup + hold
        self.release_step = start + len(_SWING)
        actions = np.tile(stand, (self.release_step + 47, 1))
        t = _ease(np.arange(1, start + 1)[:, None] / windup)
        actions[:start, _UPPER] += t * (_WINDUP - stand[_UPPER])
        actions[:start, _LEGS] = t * ([-0.625, 0.0, 1.25, -0.70] * 2)

        actions[start:self.release_step, _LEGS] = _DRIVE
        actions[start:self.release_step, _UPPER] = _SWING

        # Absorb the landing with bent knees. Keep the torso turned while
        # the feet take the load and unwind gradually back to standing.
        follow = actions[self.release_step:]
        follow[:, 43] = 1.0
        k = np.arange(len(follow))[:, None]
        extend = np.clip((k - 4) / 6, 0.0, 1.0)
        legs = (_TUCK + extend * (_LAND - _TUCK)) * (1 - _ease((k - 14) / 26))
        brace = np.clip(np.minimum((k - 17) / 5, (46 - k) / 13), 0.0, 1.0)
        for offset in (0, 6):
            follow[:, np.array([0, 1, 3, 4, 5]) + offset] = legs + brace * _BRACE_LEG
        follow[:, _UPPER] += (1 - _ease((k - 11) / 32)) * (_REACH - stand[_UPPER])
        follow[:, 12:15] += brace * _BRACE_WAIST

        # Brake the arm in two stages to limit contact with the torso.
        follow[:3, 12:15] = [0.6034655, 0.52, 0.52]
        follow[:3, 29:36] = [-1.9734002, -0.793583, -0.9386853, helper.high[32], -0.2966917, 0.8864474, 0.7239818]
        follow[3:6, 29:36] = [-2.7217921, -1.2072793, 0.3245469, 0.3080934, -0.8367644, 0.5576894, 0.9251306]
        self.actions = np.clip(actions, helper.low, helper.high)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        step = round(float(obs["time"][0]) / self.dt)
        action = self.actions[min(step, len(self.actions) - 1)].copy()
        k = step - self.release_step
        if k < 8:
            return action

        # World vertical expressed in the pelvis frame, independent of yaw.
        w, x, y, z = obs["root_quat"]
        up_x = 2 * (x * z - w * y)
        up_y = 2 * (y * z + w * x)
        if k == 8:
            # Use the tilt in flight to shift the feet under the body.
            shift = -0.01 - 0.84 * (up_y - 0.196) - 1.05 * (up_x + 0.415)
            self.hip_adjustment = np.clip(shift, -0.037, 0.03)
        if k < 30:
            weight = min(1.0, (k - 7) / 3, (30 - k) / 12)
            action[[1, 7]] += weight * self.hip_adjustment
        elif k >= 36:
            # Pitch feedback damps residual fore-aft rocking on the feet.
            correction = -0.25 * up_x + 0.08 * obs["root_angvel"][1] - 0.012
            weight = min(1.0, (k - 35) / 18)
            action[[4, 10]] += weight * np.clip(correction, -0.05, 0.05)
        return action
