"""Observation-based Big Air controller for the 43-actuator G1."""

from __future__ import annotations

import math

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


def _clip(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, x))


def _attitude(quat: np.ndarray) -> tuple[float, float]:
    # Factor pitch out first so it stays continuous through a vertical ski
    # attitude. The single wrap at inversion is handled in the flight error.
    w, x, y, z = quat
    pitch = math.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y))
    roll = math.asin(_clip(2 * (w * x - y * z), -1, 1))
    return pitch, roll


def _centroidal_state(obs: dict, pitch: float) -> tuple[complex, complex, float]:
    """Estimate COM position, velocity and pitch momentum from proprioception.

    The sagittal model uses z + i*x for points and vectors. A positive pitch
    rotates the vertical axis towards +x. Both sides follow the same pitch
    commands, so the model mirrors one chain and uses paired limb masses.
    """
    q, dq = obs["joint_pos"], obs["joint_vel"]
    angle, rate = pitch, obs["root_angvel"][1]
    direction = complex(math.cos(angle), math.sin(angle))
    pos = vel = 0j
    parts = []

    def segment(joint, offset, mass, inertia, center):
        nonlocal angle, rate, direction, pos, vel
        pos += offset * direction
        vel += offset * direction * 1j * rate
        if joint is not None:
            angle += q[joint]
            rate += dq[joint]
            direction = complex(math.cos(angle), math.sin(angle))
        arm = center * direction
        parts.append((mass, pos + arm, vel + arm * 1j * rate, inertia * rate))

    # Approximate grouped G1 segments in SI units, starting at the pelvis.
    segment(None, 0, 4.113, 0.0123, -0.069)
    root = pos, vel, direction, angle, rate
    segment(0, -0.1027, 9.144, 0.1545, -0.159 + 0.021j)  # thighs
    segment(3, -0.337, 3.864, 0.0226, -0.121 + 0.005j)  # shins
    segment(4, -0.300, 1.364, 0.0037, -0.029 + 0.023j)  # feet
    pos, vel, direction, angle, rate = root
    segment(14, 0.044 - 0.004j, 7.818, 0.1098, 0.185 + 0.002j)  # torso
    segment(15, 0.248 + 0.004j, 4.190, 0.0278, -0.094 + 0.004j)  # upper arms
    segment(18, -0.197 + 0.016j, 3.901, 0.0407, -0.010 + 0.180j)  # forearms and hands

    mass = sum(m for m, _, _, _ in parts)
    com = sum(m * p for m, p, _, _ in parts) / mass
    velocity = sum(m * v for m, _, v, _ in parts) / mass
    momentum = sum(
        m * ((p - com).conjugate() * v).imag + spin
        for m, p, v, spin in parts
    )
    x, _, z = obs["root_pos"]
    vx, _, vz = obs["root_linvel"]
    return com + complex(z, x), velocity + complex(vz, vx), momentum


def _time_to_land(com: complex, velocity: complex, slope: float) -> float:
    # Intersect a ballistic COM trajectory with the deck through (2.5, 7.5),
    # allowing 0.765 m of vertical clearance for the extended landing stance.
    grade = math.tan(-slope)
    height = com.real - 7.50 + (com.imag - 2.5) * grade
    speed = velocity.real + grade * velocity.imag
    return (speed + math.sqrt(max(0, speed**2 + 19.62 * (height - 0.765)))) / 9.81


def _stance(a: np.ndarray, hip: float, knee: float, ankle: float, waist: float) -> None:
    """Symmetric pitch targets in G1 actuator order."""
    a[0] = a[6] = hip
    a[3] = a[9] = knee
    a[4] = a[10] = ankle
    a[14] = waist


class SubmittedPolicy(AthletePolicy):
    name = "Kicker"

    def reset(self, meta: dict) -> None:
        self.helper = G1StandingHelper(meta)
        self.dt = meta["control_dt"]
        self.prev_error = 0.0
        self.error_rate = 0.0
        self.recovery_start = None
        self.push_start = None
        self.launch = None
        self.trim_start = None
        self.touchdown = None

    def _approach(self, a, obs, t, pitch):
        x = obs["root_pos"][0]
        vx = obs["root_linvel"][0]
        # Ease into a loaded stance on the straight part of the in-run.
        crouch = _clip(t - 0.5)
        crouch = crouch * crouch * (3 - 2 * crouch)
        knee = 1.36 * crouch
        lean = 0.22 * crouch
        hip = -0.5 * knee - lean
        ankle = -0.5 * knee + 0.04 * crouch
        waist = 0.20 * crouch

        if x > -1.28 and self.push_start is None:
            self.push_start = t
        if self.push_start is not None:
            # Load the tails to initiate the front flip, then extend the legs.
            bend = 1 - _clip((t - self.push_start - 0.06) / 0.08)
            _stance(a, bend * hip, bend * knee * 0.91, bend * ankle - 0.065, waist * bend)
            return

        # Anticipate the normal of the 11.5 m radius transition. Shorten
        # the lookahead at the exit so the ankles settle on the kicker.
        lookahead = 0.05 if x < -2.9 else 0.02
        sine = (x + vx * lookahead + 7.06) / 11.5
        slope = _clip(math.asin(_clip(sine, -1, 1)), -0.4538, 0.4363)
        error = pitch + slope - lean
        self.error_rate = 0.7 * self.error_rate + 0.3 * (error - self.prev_error) / self.dt
        self.prev_error = error
        balance = _clip(0.7 * error + 0.12 * self.error_rate, -0.14, 0.14)
        load = _clip(min((-3 - x) / 3, (x + 13) / 1.8))
        # If the skis catch in the curve, briefly bring them farther forward
        # under the body. Release the extra flexion before the push.
        if -11.0 < x < -4.0 and error > 0.11 and self.recovery_start is None:
            self.recovery_start = t
        if self.recovery_start is not None:
            age = t - self.recovery_start
            hip -= 0.15 * _clip(min((age + self.dt) / 0.09, (0.32 - age) / 0.14))
        _stance(a, hip, knee * 0.91, ankle + balance + 0.045 * load, waist)

    def _flight(self, a, t, pitch, roll, momentum, remaining):
        # For the open pose I is about 2.87 kg m². Tucking adds about
        # 0.44 to 1/I. Solve angle = momentum * integral(dt/I) for the
        # time to open, aiming just past one full forward revolution.
        if self.launch is None:
            self.launch = t
            needed = (6.83 - pitch) / max(5.0, momentum)
            self.open_time = _clip((needed - remaining / 2.87) / 0.44, 0.19, 0.86)

        elapsed = t - self.launch
        tuck = _clip((elapsed + self.dt) / 0.17)
        extend = _clip((elapsed - self.open_time + self.dt) / 0.21)
        compact = tuck * (1 - extend)
        _stance(
            a,
            -1.96 * compact - 0.80 * extend,
            2.45 * compact + extend,
            (-0.1 - 0.4 * tuck) * (1 - extend) - 0.46 * extend,
            0.37 * compact - 0.20 * extend,
        )
        a[15] = a[29] = 0.20 + (0.02 - 0.20) * compact  # reach toward the skis
        a[1] = a[7] = _clip(-1.38 * roll, -0.20, 0.20) * extend

        # Once the limbs stop unfolding, estimate the residual pitch error.
        # A short knee bend speeds up the flip. Straightening slows it down.
        if self.trim_start is None and elapsed > self.open_time + 0.29:
            predicted = pitch + momentum * remaining / 2.87
            error = (0.56 - predicted + math.pi) % (2 * math.pi) - math.pi
            self.trim = _clip(error / max(0.23, remaining - 0.32), -0.8, 0.8)
            self.trim_start = t
            self.trim_duration = max(0.24, remaining - 0.14)
        if self.trim_start is not None:
            phase = (t - self.trim_start) / self.trim_duration
            bend = self.trim * _clip(4 * min(phase, 1 - phase))
            _stance(a, -0.80 - 0.5 * bend, 1 + bend, -0.46 - 0.5 * bend, -0.20)

    def _ride_out(self, a, t, pitch, roll, momentum):
        if self.touchdown is None:
            self.touchdown = t
        age = t - self.touchdown
        a[1] = a[7] = _clip(-1.38 * roll, -0.20, 0.20)
        # Brace briefly, absorb the compression, then rise gradually while
        # using the skis to damp the remaining angular momentum.
        if age <= 0.03:
            _stance(a, -0.8, 1.0, -0.46, -0.2)
            return
        rise = _clip((age - 0.10) / 0.36)
        error = pitch - 0.60
        balance = _clip(0.8 * error + 0.035 * momentum, -0.15, 0.15)
        _stance(
            a,
            -0.94 + 0.055 * rise,
            1.80 - 0.45 * rise,
            -0.84 + 0.20 * rise + balance,
            -0.20 + _clip((age - 0.09) / 0.15) * (0.07 - 0.7 * error),
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        a = self.helper.stand_action.copy()
        t = obs["time"][0]
        pitch, roll = _attitude(obs["root_quat"])
        if obs["landed"][0]:
            _, _, momentum = _centroidal_state(obs, pitch)
            self._ride_out(a, t, pitch, roll, momentum)
        elif obs["airborne"][0]:
            com, velocity, momentum = _centroidal_state(obs, pitch)
            remaining = _time_to_land(com, velocity, obs["landing_slope"][0])
            self._flight(a, t, pitch, roll, momentum, remaining)
        else:
            self._approach(a, obs, t, pitch)
        return np.clip(a, self.helper.low, self.helper.high)
