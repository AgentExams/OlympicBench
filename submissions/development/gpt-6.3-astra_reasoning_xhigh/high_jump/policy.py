"""Two-foot high jump for the Unitree G1.

The position servos track a symmetric motion optimized in offline rollouts.
The robot first stabilizes on both feet, drives out of a deep squat and
spreads its legs to keep the heels up at the bar. A pitch measurement
during descent adjusts the leg and upper-body targets for touchdown.
"""

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# Piecewise linear keyframes at 50 Hz, relative to the start of the squat. Joint targets
# in radians, in the order given by _LEFT. The waist is shared.
#    frame, hip pitch, knee, ankle pitch, waist pitch, shoulder pitch,
#           elbow, shoulder roll, hip roll, hip yaw, ankle roll, shoulder yaw
_LEFT = [0, 3, 4, 14, 15, 18, 16, 1, 2, 5, 17]
_RIGHT = [6, 9, 10, 14, 29, 32, 30, 7, 8, 11, 31]
_MIRROR = np.array([1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1])
_MOTION = np.array([
    # Countermovement
    (0, -0.103333333, 0.191666667, -0.085, 0.026666667, 0.29, 1.358333333, 0.25, 0, 0, 0, 0),
    (5, -0.62, 1.15, -0.51, 0.16, 0.74, 1.75, 0.5, 0, 0, 0, 0),
    (10, -1.195, 1.75, -0.776666667, 0.276666667, 0.69, 1.708333333, 0.583333333, 0, 0, 0, 0),
    (11, -1.31, 1.87, -0.83, 0.3, 0.68, 1.7, 0.6, 0, 0, 0, -0.014091862),
    (15, -1.739944353, 2.528426409, -0.660461107, 0.153129716, 0.182618726, 1.629372299, 0.035955611, 0, 0, 0, -0.070459308),
    # Drive the hips and knees, then push off the toes
    (16, -0.950387821, 2.153965207, -0.659315669, 0.268194169, 0.706388037, 1.385602278, 0.959117578, 0, 0, 0, -0.034214877),
    (18, -0.454208077, 1.386249287, -0.833366548, 0.116617267, -0.023833451, 1.393046036, 1.304900715, 0, 0, 0, 0.038273984),
    (19, -0.104324755, 1.002391327, -0.87267, 0.136527226, -0.359735335, 1.315140312, 1.477792284, 0, 0, 0, 0.074518415),
    (20, -0.165662155, 0.536517834, -0.845043405, 0.122771721, -0.60663002, 1.329227742, 1.734681167, 0, 0, 0, 0.051052047),
    (21, -0.226999554, 0.07064434, -0.729432463, 0.109016216, -0.853524705, 1.343315173, 1.99157005, 0, 0, 0, 0.027585679),
    (22, -0.231223479, -0.087267, -0.68808404, 0.109329635, -1.189916084, 1.275975457, 2.248458932, 0, 0, 0, 0.004119312),
    (23, -0.202095067, -0.087267, -0.337536874, -0.050561997, -1.341117813, 1.385754775, 1.954821871, 0, 0, 0, -0.019347056),
    (24, -0.192931567, 0.176293341, 0.129595553, -0.235433734, -1.472811136, 1.434190372, 1.66118481, 0, 0, 0, -0.199203449),
    (25, -0.070515605, 0.041779283, 0.478806691, -0.149708265, -1.3107235, 0.875449348, 1.85907337, 0, 0, 0, -0.379059842),
    (26, 0.275585171, -0.087267, 0.514729996, 0.02505732, -1.159334103, 0.906949995, 2.05696193, 0, 0, 0, -0.558916235),
    # Open into a straddle, holding the feet high until the hips pass
    (27, 0.275585171, -0.087267, 0.514729996, 0.02505732, -1.159334103, 0.906949995, 2.05696193, 0, 0, 0, -0.558916235),
    (31, -0.331682234, 0.028318347, 0.196292969, -0.355780664, -0.732014769, 1.903848596, 1.276391676, 0.970347073, -0.316403974, 0.106508567, -0.545499485),
    (32, -0.483499085, 0.057214684, 0.116683712, -0.45099016, -0.625184936, 2.0944, 1.081249113, 1.212933842, -0.395504967, 0.133135709, -0.542145298),
    (33, -0.502562031, 0.033105809, 0.088601004, -0.370141454, -0.667379519, 2.0944, 1.059830981, 1.254162651, -0.316026351, 0.116915141, -0.506421637),
    (34, -0.521624977, 0.008996935, 0.060518296, -0.289292748, -0.709574102, 2.056693281, 1.03841285, 1.29539146, -0.236547735, 0.100694572, -0.470697977),
    (37, -0.578813815, -0.063329688, -0.023729827, -0.04674663, -0.836157851, 1.912123332, 0.974158455, 1.419077888, 0.001888113, 0.052032867, -0.363526995),
    (38, -0.597876761, -0.087267, -0.051812535, 0.034102076, -0.878352435, 1.86393335, 0.952740323, 1.460306697, 0.081366729, 0.035812298, -0.327803335),
    (43, -0.693191491, -0.087267, -0.192226074, 0.438345605, -1.08932535, 1.622983436, 0.845649665, 1.666450744, 0.478759809, -0.045290545, -0.149185033),
    (45, -0.609704367, -0.087267, -0.151402349, 0.51217081, -1.033347748, 1.621776653, 0.846979301, 1.707610201, 0.392936369, -0.046739823, -0.1646709),
    (46, -0.567960805, -0.087267, -0.130990487, 0.52, -1.005358946, 1.621173261, 0.84764412, 1.72818993, 0.350024649, -0.047464462, -0.172413834),
    (52, -0.317499431, -0.087267, -0.008519313, 0.52, -0.837426139, 1.617552911, 0.85163303, 1.851668303, 0.092554328, -0.051812298, -0.218871436),
    (54, -0.456051548, -0.087267, -0.176366511, 0.52, -0.667215388, 1.567443084, 0.85893143, 1.740151141, 0.077537295, 0.007235784, -0.244521136),
    (55, -0.525327606, -0.087267, -0.26029011, 0.487706404, -0.582110013, 1.542388171, 0.862580629, 1.68439256, 0.070028779, 0.036759825, -0.257345987),
    (59, -0.802431839, -0.087267, -0.595984507, 0.110569575, -0.241688511, 1.442168518, 0.877177429, 1.461358237, 0.039994713, 0.154855988, -0.308645388),
    # Close the straddle, flex on impact and settle in a squat
    (69, -1.141813932, 0.85344363, 0.077296188, 0.039658087, 0.535190308, 1.226062112, 1.008049373, 0.171522352, 0, -0.171522352, 0),
    (74, -0.497833237, 0.63346845, -0.174707664, 0.483790254, 0.564269264, 0.543892216, 0.687299173, 0.123004504, 0, -0.123004504, 0),
    (79, -0.705599161, 1.43285282, -0.507045858, 0.493091943, 0.08896721, 1.211213074, 0.727296595, 0.067540892, 0, -0.067540892, 0),
    (85, -1.040771346, 1.437614252, -0.56085165, -0.166590829, -0.192612058, 1.418359374, 0.232572807, 0.030541257, 0, -0.030541257, 0),
    (91, -0.832637586, 1.365287331, -0.601088896, 0.107128792, -0.360188208, 1.272310549, 0.639758196, -0.045861834, 0, 0.045861834, 0),
])


# Each row scales hip, knee, ankle, waist and shoulder pitch respectively
# by the deviation in pelvis orientation at the end of the straddle.
_LANDING_GAINS = np.array([
    (59, 0, 0, 0, 0, 0),
    (69, -4.35468, -3.13682, -0.77266, 1.00805, 2.27575),
    (74, -3.15417, -0.21921, 0.29594, 0.28881, 1.41493),
    (79, -0.92884, -0.05615, 1.88561, 1.99565, 4.12865),
    (85, -0.24904, -1.87420, 0.09656, 1.15890, -0.88987),
    (91, 0, 0, 0, 0, 0),
])


def _interpolate(table: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Expand a table of (tick, joint values...) into one pose per control step."""
    return np.column_stack([
        np.interp(ticks, table[:, 0], column) for column in table[:, 1:].T
    ])


def _landing_adjustment(obs: dict[str, np.ndarray]) -> float:
    # Twice the quaternion y component approximates pitch near upright.
    # Subtract the value measured at the same point in the reference jump.
    reference_pitch = -0.054064
    error = 2 * obs["root_quat"][2] - reference_pitch
    # Forward lean needs a smaller correction to avoid over-flexing the hips.
    correction = np.interp(
        error,
        [-0.53, -0.36, -0.27, -0.15, 0, 0.12, 0.22, 0.35],
        [-0.55, -0.36, -0.29, -0.16, 0, 0.097, 0.163, 0.219],
    )
    # With less horizontal travel, plant the feet a little further back
    # so that the mat's reaction force does not tip us back toward the bar.
    shortfall = max(0.0, 0.125 + obs["dist_to_bar"][0])
    bias = min(0.04, 0.30 * shortfall) if error < 0 else min(0.012, 0.10 * shortfall)
    return float(correction - bias)


class SubmittedPolicy(AthletePolicy):
    name = "straddle_jump"

    def reset(self, meta: dict[str, Any]) -> None:
        robot = G1StandingHelper(meta)
        self.stand = robot.stand_action
        self.low, self.high = robot.low, robot.high
        self.tick = -55  # 1.1 s to settle the initial stance
        # Interpolate once. Wrists and fingers retain their standing targets.
        ticks = np.arange(int(_MOTION[-1, 0]) + 1)
        poses = _interpolate(_MOTION, ticks)
        self.motion = np.tile(self.stand, (len(ticks), 1))
        self.motion[:, _LEFT] = poses
        self.motion[:, _RIGHT] = poses * _MIRROR
        self.gains = _interpolate(_LANDING_GAINS, ticks)
        self.adjustment = 0.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        tick = self.tick
        self.tick += 1
        if tick < 0:
            # Damp sway about both ankles before loading the legs.
            target = self.stand.copy()
            _, roll, pitch, _ = obs["root_quat"]
            vx, vy, _ = obs["root_linvel"]
            target[[4, 10]] += 0.90 * pitch + 0.13 * vx
            target[[5, 11]] += 0.80 * roll - 0.08 * vy
            return np.clip(target, self.low, self.high)

        # Sample once after the apex. As the knees absorb the landing,
        # the gains fade out so the final squat is independent of pitch.
        if tick == 60:
            self.adjustment = _landing_adjustment(obs)

        k = min(tick, len(self.motion) - 1)
        target = self.motion[k].copy()
        if self.adjustment:
            target[_LEFT[:5]] += self.adjustment * self.gains[k]
            target[_RIGHT[:5]] = target[_LEFT[:5]]
        return np.clip(target, self.low, self.high)
