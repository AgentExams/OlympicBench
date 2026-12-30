"""A timed G1 golf swing with stance compensation and ankle feedback."""

import numpy as np

from olympics.sdk import AthletePolicy


# Joint targets in radians. Keep the finger targets fixed throughout the swing.
_ADDRESS = np.zeros(43)
_ADDRESS[[15, 16, 18, 23]] = [0.2, 0.2, 1.28, 1.04]
_ADDRESS[[29, 30, 32, 34, 37]] = [0.2, -0.2, 1.28, -0.12, -1.04]

# Waist and right arm. The top and finish are relative to address.
_SWING = np.r_[12:15, 29:36]
_TOP = np.array([-.7, 0., 0., -.55, -.95, -.45, -.5, .55, 0., -.6])
_FINISH = _ADDRESS[_SWING] + [.4, 0., 0., -.4, -.65, .4, -.35, .05, -.3, .55]
_BRAKE = np.array([
    [0.67783816, 0.47950279, -0.17591887, -0.38603566, -1.01010903, 0.67585468, 1.49287611,
     -0.50437445, -0.65503457, 1.28196091],
    [0.41246981, 1.09682197, 0.18682929, -0.37469299, -1.16532337, 0.82791616, 2.01750742,
     -0.20762381, -0.07325081, 1.99135442],
])

# Hip, knee and ankle pitch during the weight transfer.
_LEGS = np.array([
    [-0.17801398, 0.02527122, 0.15274276],
    [-0.27051209, -0.05660668, 0.32711876],
])
_BRAKE_END = (15.47358954, 22.60250860)

# Offline trajectory optimization in the public event. Each row controls
# both legs, the waist, left shoulder and elbow, and the complete right arm.
_ACTIVE = np.r_[0:19, 29:36]
_KEYFRAMES = np.array([
    [0.02174688, 0.02327795, -0.01616038, -0.06702753, 0.03204084, -0.03625187, 0.03806993,
     -0.06088361, 0.00637208, -0.03198328, 0.0095018, -0.00547327, 0.41672988, 0.52,
     0.36602124, -0.12753625, -0.05762253, -0.18062167, 1.44364126, 0.32868683,
     -0.41850331, 0.06195815, 0.98802984, -0.76051036, 0.72124384, -0.45881712],
    [0.02174688, 0.02327795, -0.01616038, -0.06702753, 0.03204084, -0.03625187, 0.03806993,
     -0.06088361, 0.00637208, -0.03198328, 0.0095018, -0.00547327, 2.59640683, 0.52, -0.52,
     -0.12753625, -0.05762253, -0.18062167, 1.44364126, -0.78376226, -0.09591568,
     0.7608066, 2.0944, -0.0130198, 1.17714932, 0.53724526],
    [0.11423526, -0.05282643, 0.15479891, -0.0158016, -0.08188459, -0.01846929, 0.01025482,
     0.01239215, 0.03439332, -0.00297285, -0.05386655, 0.06048033, 2.59640683, 0.52, -0.52,
     -0.35401037, 0.22641671, -0.07420268, 1.02074935, -0.78376226, -0.09591568, 0.7608066,
     2.0944, -0.0130198, 1.17714932, 0.53724526],
    [0.11423526, -0.05282643, 0.15479891, -0.0158016, -0.08188459, -0.01846929, 0.01025482,
     0.01239215, 0.03439332, -0.00297285, -0.05386655, 0.06048033, 0.83279997, 0.12904596,
     0.52, -0.35401037, 0.22641671, -0.07420268, 1.02074935, 0.15735148, -1.02820449,
     0.90040826, 0.90323457, -0.08731176, 0.26369213, 1.17541808],
    [0.11423526, -0.05282643, 0.15479891, -0.0158016, -0.08188459, -0.01846929, 0.01025482,
     0.01239215, 0.03439332, -0.00297285, -0.05386655, 0.06048033, 1.09947281, -0.52, 0.52,
     -0.35401037, 0.22641671, -0.07420268, 1.02074935, 0.10221464, -1.3171318, 0.95091626,
     0.72686447, 0.0689886, 0.25847202, 1.01544197],
    [0.11423526, -0.05282643, 0.15479891, -0.0158016, -0.08188459, -0.01846929, 0.01025482,
     0.01239215, 0.03439332, -0.00297285, -0.05386655, 0.06048033, 1.06278591, 0.36288332,
     0.25678756, -0.35401037, 0.22641671, -0.07420268, 1.02074935, 0.2390982, -1.1321912,
     0.74028274, 1.705333, -0.18934356, -0.35149619, 1.42867662],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.3856762, 0.52,
     0.26813599, 0.2, 0.2, 0.0, 1.28, 0.14325138, -1.29001213, 0.93046648, 1.87032835,
     -0.4599029, -0.28214848, 1.45927866],
])

# The two trajectories differ in the hip drive, torso turn and arm release.
_CORRECTION = np.array([
    [-0.00855033, 0.00716616, 0.01115738, -0.00546554, -0.00098036, -0.04360989,
     0.01135235, 0.02722909, 0.00895363, 0.00319134, -0.02483448, -0.04741454, 0.01601969,
     0.02636301, 0.03108744, 0.01756824, -0.01085796, 0.0085743, -0.04564619, 0.00099098,
     0.01591929, -0.03112351, -0.01035427, 0.03385963, 0.04100264, 0.10654949, -0.05990025,
     -0.02290799, -0.03950207, 0.02370762, 0.07619106, -0.14873214],
    [-0.02695914, -0.02404615, -0.00988484, 0.01410886, 0.01455043, -0.04120941,
     -0.03667922, -0.00635241, -0.020374, -0.00339889, 0.00417822, 0.00830764, -0.00304858,
     0.00696749, 0.05054781, 0.06554146, -0.01007466, -0.01391714, -0.07292246, 0.02232524,
     0.00023089, 0.04023128, -0.00097023, 0.01606816, -0.00719801, 0.16368594, 0.05106598,
     -0.06963048, -0.07499077, 0.09057765, -0.05918895, -0.06639886],
])

# Linear fit of the contact offset from pelvis position, yaw, quaternion
# tilt components, and horizontal velocity at the top of the backswing.
_REFERENCE = np.array([
    .36487254, .48974250, -1.98109968, -.01291186, -.00909314, -.00669991, .05560907,
])
_OFFSET = np.array([
    [-.31616, -.72376, .44538, -27.08553, 32.58469, -.46928, -.17444],
    [.08093, -.69004, .34276, -5.49177, 7.42896, -.16149, -.18250],
])


def _downswing(obs):
    w, x, y, z = obs["root_quat"]
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    state = np.array([*obs["root_pos"][:2], yaw, x, y, *obs["root_linvel"][:2]])
    side, depth = _OFFSET @ (state - _REFERENCE)
    # Reach farther when the predicted strike approaches the bottom edge.
    extended = depth + .3 * side < -.001
    adjust = _CORRECTION[int(extended)]
    targets = np.tile(_ADDRESS, (11, 1))
    targets[:, _ACTIVE] = np.repeat(_KEYFRAMES, [3, 2, 1, 1, 1, 1, 2], axis=0)
    joints = [0, 1, 2, 4, 6, 7, 8, 10, 12, 14, 33]
    targets[:3, joints] += adjust[:11]
    targets[:2, [29, 32]] += adjust[11:13]
    # At the limit of reach, adjust shoulder pitch and elbow together
    # to move the contact point back inside the face.
    if depth < -.019 and side < -.016:
        targets[:2, 29] += .060
        targets[:2, 32] -= .048
    targets[3:6, joints] += adjust[13:24]
    targets[6:9, [12, 13, 14, 29, 30, 31, 32, 33]] += adjust[24:]
    return targets, extended


class SubmittedPolicy(AthletePolicy):
    name = "Fairway"

    def reset(self, meta):
        self.tick = 0
        self.previous = None
        self.velocity = np.zeros(2)
        self.low = meta["action_low"]
        self.high = meta["action_high"]
        self.drive = None
        self.extended = False

    def act(self, obs) -> np.ndarray:
        i = self.tick
        self.tick += 1
        action = _ADDRESS.copy()
        if i < 60:
            # Raise the club for 0.9 s and settle at the top for 0.3 s.
            phase = min(1.0, (i + 1) / 45)
            action[_SWING] += (.5 - .5 * np.cos(np.pi * phase)) * _TOP
        elif i < 71:
            if self.drive is None:
                self.drive, self.extended = _downswing(obs)
            action = self.drive[i - 60]
        else:
            # Absorb the turn, then ease the upper body into a steady pose.
            elapsed = i - 71
            phase = np.clip((elapsed - 2) / 28, 0., 1.)
            blend = .5 + .5 * np.cos(np.pi * phase)
            last = self.drive[-1, _SWING]
            action[_SWING] = _FINISH + blend * (last - _FINISH)
            mode = int(self.extended)
            brake = np.clip((_BRAKE_END[mode] - elapsed) / 10, 0., 1.)
            action[_SWING] += brake * (_BRAKE[mode] - action[_SWING])
            action[[0, 3, 4]] = action[[6, 9, 10]] = _LEGS[mode] * brake

            # Balance over the feet. Project displacement onto the forward
            # and right axes and damp its filtered rate at the ankles.
            mid = .5 * (obs["left_foot_pos"] + obs["right_foot_pos"])
            dx, dy = (obs["root_pos"] - mid)[:2]
            w, x, y, z = obs["root_quat"]
            c, s = 1 - 2 * (y*y + z*z), 2 * (w*z + x*y)
            lean = np.array([dx*c + dy*s, dx*s - dy*c])
            if self.previous is not None:
                self.velocity = .6 * self.velocity + 20 * (lean - self.previous)
            self.previous = lean
            pitch, roll = np.clip(.85 * lean + .135 * self.velocity, -.14, .14)
            action[[4, 10]] += pitch
            action[[5, 11]] += .8 * roll

        return np.clip(action, self.low, self.high)
