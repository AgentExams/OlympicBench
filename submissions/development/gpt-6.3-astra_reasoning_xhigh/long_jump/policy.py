"""Two-foot long jump with a timed push and an adaptive landing."""

from math import atan2, sqrt

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# The G1 starts almost upright. Let the ankle servos settle before loading
# both legs so small differences in the starting pose have less effect.
_SETTLE = 124
_DT = 0.02
_MIDFLIGHT = 50

# Symmetric motion optimized offline. Times are 50 Hz frames after settling.
# Columns are frame, hip pitch, knee, ankle pitch, waist pitch, shoulder
# pitch, elbow and outward shoulder roll. All targets are in radians.
_LAUNCH = np.array([
    [ 0,  0.1299416, -0.0872670,  0.0569739,  0.4135577,  0.8385511,  0.8958704,  0.2500000],
    [ 1, -0.0078130,  0.0332008, -0.0419718,  0.4032009,  0.9438642,  1.0012782,  0.2500000],
    [ 5, -0.5588314,  0.7000883, -0.4377548,  0.3617735,  1.3651166,  1.4229093,  0.2500000],
    [10, -1.5381211,  2.2338239, -0.8244550, -0.0201230, -0.8559343,  1.1793218,  0.2500000],
    [11, -1.7339791,  2.5405710, -0.8726700, -0.0965023, -1.3001444,  1.1306043,  0.2500000],
    [12, -1.8041249,  2.5148004, -0.7163428, -0.1001002, -1.1096273,  1.1397679,  0.2500000],
    [15, -2.0145624,  2.4374885, -0.1599864, -0.1108939, -0.5380759,  1.1672587,  0.2500000],
    # Reverse the crouch, drive the knees and swing the arms up together.
    [16, -0.9046942,  1.1388894, -0.3377697,  0.2394164, -1.2810049,  1.2788416,  0.2500000],
    [17,  0.1099474, -0.0872670, -0.5468961,  0.3607667, -1.9070386,  1.9714446,  0.2500000],
    [18, -0.1600905, -0.0872670, -0.4314354, -0.0439363, -1.6594078,  1.3980096,  0.2500000],
    [19, -0.2892051, -0.0570725, -0.3415467, -0.2326287, -1.6146333,  0.6979072,  0.2500000],
    [20,  0.3254869, -0.0872670,  0.1403952, -0.2945605, -1.4186668,  0.1947237,  0.2500000],
    [21,  1.0286528, -0.0872670,  0.5236000, -0.1072457, -1.4037975,  0.0356458,  0.2500000],
    [22,  0.4640545, -0.0872670,  0.5236000,  0.1280828, -1.6802383,  0.3060502,  0.2500000],
    [23,  0.0282004, -0.0872670,  0.5236000,  0.5066933, -2.1542546,  1.1417869,  0.2500000],
    [24, -0.4689416, -0.0872670,  0.5236000,  0.5200000, -2.7236192,  1.3463797,  0.2500000],
    [25, -0.4491506, -0.0872670,  0.5236000,  0.5200000, -2.3113663,  1.4756861,  0.2500000],
    [26, -0.5250055, -0.0872670,  0.5236000,  0.5200000, -2.4016312,  1.5175014,  0.2600000],
    # Recover the trailing feet and tuck.
    [27, -0.5675046, -0.0398118,  0.5236000,  0.5200000, -2.3763594,  1.5062512,  0.2700000],
    [28, -0.6100036,  0.0981505,  0.5187531,  0.4632394, -2.3510875,  1.4950009,  0.2800000],
    [32, -0.7800000,  0.6500000,  0.0000000,  0.0800000, -2.2500000,  1.4500000,  0.3200000],
    [42, -1.1500000,  1.1000000, -0.1500000,  0.2800000, -1.6500000,  1.2300000,  0.5000000],
    [50, -1.30, 1.10, -0.18, 0.26, -1.45, 1.20, 0.52],
])

# Reach forward, then yield at the knees on impact and come back over the feet.
_LANDING = np.array([
    [60, -1.843139,  1.151512, -0.300749,  0.243913, -1.286442,  0.967692,  0.635565],
    [68, -1.908476,  0.842238, -0.394497,  0.309844, -0.901979,  0.902503,  0.536884],
    [71, -1.563698,  1.441463, -0.453669,  0.500665, -1.986458,  1.019469,  0.585498],
    [74, -1.667767,  2.105733, -0.747013,  0.422741, -2.007582,  0.900705,  0.507159],
    [79, -1.625482,  2.404103, -0.594201,  0.122700, -0.990472,  0.869433,  0.502725],
    [86, -1.264551,  2.043739, -0.712324,  0.286577, -0.947335,  0.873662,  0.319035],
])

# For larger deviations in flight, bend the knees earlier and keep the
# arms further forward to reduce the risk of falling back on the sand.
_COMPACT = np.array([
    [-1.65, 1.22, -0.35, 0.28, -1.32, 1.09, 0.54],
    [-1.85, 1.15, -0.31, 0.35, -1.23, 1.14, 0.55],
    [-1.75, 1.45, -0.35, 0.38, -1.48, 1.25, 0.50],
    [-1.66, 1.94, -0.60, 0.39, -1.60, 1.12, 0.50],
    [-1.54, 2.05, -0.70, 0.34, -1.28, 1.07, 0.47],
    [-1.26, 1.95, -0.70, 0.30, -1.20, 1.20, 0.37],
])

# Joint offsets per radian of excess pitch during the reach and impact.
_PITCH_GAINS = np.array([
    [-1.40, -0.8, 0.28, 0.32, 1.5, 0.24, 0.24],
    [-1.75, -1.2, 0.22, 0.30, 1.9, 0.50, 0.25],
    [-1.60, -1.0, 0.26, 0.25, 1.9, 0.53, 0.25],
    [-0.70, -0.5, 0.10, 0.02, 0.9, 0.21, 0.20],
])


class SubmittedPolicy(AthletePolicy):
    name = "G1 long jump"

    def reset(self, meta):
        self.g1 = G1StandingHelper(meta)
        self.launch = self._sample(_LAUNCH, np.arange(_MIDFLIGHT))
        self.landing = None

    def _sample(self, poses, frames):
        """Interpolate, mirror across the sagittal plane and apply joint limits."""
        times = poses[:, 0]
        angles = np.column_stack([np.interp(frames, times, c) for c in poses[:, 1:].T])
        actions = np.tile(self.g1.stand_action, (len(frames), 1))
        # Left leg, waist and left arm. Only shoulder roll changes sign.
        actions[:, [0, 3, 4, 14, 15, 18, 16]] = angles
        actions[:, 6:12] = actions[:, :6]
        actions[:, 29:33] = actions[:, 15:19]
        actions[:, 30] *= -1
        return np.clip(actions, self.g1.low, self.g1.high)

    def _plan_landing(self, obs):
        # Near the apex the arms and legs are in a repeatable tuck. Use the
        # pelvis pitch to gauge rotation and adjust the reach of both feet.
        w, _, y, _ = obs["root_quat"]
        pitch = 2.0 * atan2(y, w)
        pitch_error = pitch - 0.26
        compact = np.clip((abs(pitch_error) - 0.01) / 0.065, 0.0, 1.0)
        poses = _LANDING.copy()
        poses[:, 1:] += compact * (_COMPACT - poses[:, 1:])
        reach = 1.23 * pitch_error - 0.05 - 0.01 * compact
        poses[:4, 1:] += np.clip(reach, -0.45, 0.45) * _PITCH_GAINS

        # Estimate time to foot contact ballistically. The offsets account
        # for the motion of the pelvis relative to the center of mass.
        vz = obs["root_linvel"][2] + 0.22
        drop = obs["root_pos"][2] - 0.17 * pitch - 0.41264
        remaining = (vz + sqrt(max(0.1, vz * vz + 19.62 * drop))) / 9.81
        poses[:, 0] += np.clip(remaining / _DT - 22, -5, 5)
        frames = np.arange(_MIDFLIGHT, int(np.ceil(poses[-1, 0])) + 1)
        return self._sample(np.vstack((_LAUNCH[-1], poses)), frames)

    def act(self, obs) -> np.ndarray:
        frame = round(obs["time"][0] / _DT) - _SETTLE
        if frame < 0:
            return self.g1.stand_action.copy()
        if frame < _MIDFLIGHT:
            return self.launch[frame].copy()
        if self.landing is None:
            self.landing = self._plan_landing(obs)
        index = min(frame - _MIDFLIGHT, len(self.landing) - 1)
        return self.landing[index].copy()
