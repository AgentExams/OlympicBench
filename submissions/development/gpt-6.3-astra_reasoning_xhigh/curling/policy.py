"""Curling draw with a short wind-up and a velocity-controlled release."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


# Measured launch response to the last 20 ms of the push. Each row gives
# steering offset, spin at the central effort, and vx then vy at the six
# efforts below. Velocities are in the frame of the settled stance, measured
# one control interval into free glide. Units are radians, rad/s and m/s.
_EFFORT = np.array([-.06, -.03, .0008587, .03, .06, .09])
_RESPONSE = np.array([
    [-0.1600000, -1.950701,
      1.292133,  1.354602,  1.418022,  1.476647,  1.528411,  1.566197,
     -0.140577, -0.118430, -0.087412, -0.064711, -0.041434, -0.026263],
    [-0.1300000, -1.950241,
      1.312396,  1.376538,  1.434805,  1.489587,  1.542794,  1.577998,
     -0.112602, -0.083623, -0.057004, -0.034081, -0.011433,  0.002861],
    [-0.1000000, -1.949527,
      1.332205,  1.389131,  1.450614,  1.502145,  1.552830,  1.585350,
     -0.080478, -0.054171, -0.029811, -0.007589,  0.013930,  0.027116],
    [-0.0800000, -1.930723,
      1.341342,  1.398483,  1.456110,  1.507073,  1.554046,  1.584372,
     -0.063589, -0.038221, -0.014338,  0.008223,  0.028226,  0.040651],
    [-0.0600000, -1.884703,
      1.349613,  1.404249,  1.457137,  1.507771,  1.554179,  1.582909,
     -0.049031, -0.024384, -0.000853,  0.021427,  0.040943,  0.052632],
    [-0.0400000, -1.664294,
      1.352795,  1.406636,  1.459746,  1.508286,  1.556159,  1.583560,
     -0.036180, -0.011974,  0.011710,  0.033080,  0.053172,  0.064512],
    [-0.0200000, -1.430630,
      1.352266,  1.405067,  1.459459,  1.505209,  1.545982,  1.570602,
     -0.023774, -0.000939,  0.022339,  0.043211,  0.062282,  0.072853],
    [ 0.0000000, -1.211945,
      1.355521,  1.402988,  1.446296,  1.487816,  1.529064,  1.551272,
     -0.012925,  0.009349,  0.033046,  0.057764,  0.078353,  0.087315],
    [ 0.0051353, -1.170256,
      1.354829,  1.403455,  1.443501,  1.486846,  1.527079,  1.548758,
     -0.009687,  0.015546,  0.039155,  0.063004,  0.083504,  0.092222],
    [ 0.0200000, -1.009157,
      1.342137,  1.385008,  1.432344,  1.477847,  1.514507,  1.534062,
      0.002368,  0.028317,  0.054426,  0.078544,  0.095659,  0.103452],
    [ 0.0400000, -0.806350,
      1.315658,  1.364686,  1.414848,  1.462431,  1.504091,  1.521762,
      0.023420,  0.048107,  0.072429,  0.094661,  0.112714,  0.120338],
    [ 0.0600000, -0.602585,
      1.302315,  1.352332,  1.403833,  1.453300,  1.493982,  1.507230,
      0.042896,  0.065406,  0.088617,  0.110347,  0.126986,  0.132977],
    [ 0.0800000, -0.478527,
      1.297456,  1.348968,  1.401694,  1.449179,  1.486964,  1.499250,
      0.057163,  0.079833,  0.102433,  0.122937,  0.138435,  0.144098],
    [ 0.1000000, -0.442569,
      1.296434,  1.347259,  1.400584,  1.448614,  1.484320,  1.495879,
      0.068632,  0.091514,  0.114624,  0.134024,  0.148839,  0.154250],
    [ 0.1200000, -0.442523,
      1.289882,  1.345602,  1.394971,  1.443034,  1.474216,  1.486521,
      0.081873,  0.101613,  0.128567,  0.150343,  0.164888,  0.170776],
    [ 0.1500000, -0.441933,
      1.296266,  1.352562,  1.395046,  1.446731,  1.472898,  1.486302,
      0.108407,  0.128851,  0.153204,  0.176936,  0.189882,  0.196166],
])


def _glide(x, y, vx, vy, spin, ice, guard_x):
    """Predict stopping point and lane at the guard for a batch of draws."""
    mu, curl, drift = ice
    brake = 9.81 * mu
    speed = np.hypot(vx, vy)
    angle = np.arctan2(vy, vx)
    # Midpoint integration. The contact patch experiences less longitudinal
    # drag when spinning. Sliding friction also damps spin as speed falls.
    n = 12
    dt = speed / (brake * n)
    lane = y
    half_decay = np.exp(-0.023 * dt)
    spin = spin * half_decay
    decay = half_decay**2
    for step in range(n):
        # The sliding-friction part of the spin decay scales with the
        # fraction of the initial speed still left at the midpoint.
        omega = spin * (1.0 - (step + 0.5) / n)**1.17
        mid = speed - 0.5 * dt * brake
        drag = brake * (1.0 - 0.25 * (0.145 * omega / mid)**2)
        lateral = (curl / 3) * np.tanh(0.5 * omega) + drift * np.cos(angle)
        turn = dt * lateral / np.maximum(0.25, mid)
        direction = angle + 0.5 * turn
        dx = dt * mid * np.cos(direction)
        dy = dt * mid * np.sin(direction)
        lane = np.where(x < guard_x, y + (guard_x - x) * dy / dx, lane)
        x = x + dx
        y = y + dy
        speed = speed + dt * (drift * np.sin(direction) - drag)
        angle += turn
        spin *= decay
    return x, y, lane


class SubmittedPolicy(AthletePolicy):
    name = "curling_draw"

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.tick = 0
        self.start = round(1.56 / meta["control_dt"])
        # Interpolate the calibrated response along the steering axis once.
        angles = np.arange(-160, 151, 2) / 1000
        self.steer = np.union1d(angles, _RESPONSE[:, 0])
        response = np.array([np.interp(self.steer, _RESPONSE[:, 0], column)
                             for column in _RESPONSE.T[1:]])
        self.spin = response[0]
        self.vx, self.vy = np.split(response[1:], 2)
        self.rows = np.arange(self.steer.size)

    def _aim(self, obs):
        """Select the closest draw with clearance for both granite radii."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vx, vy = obs["stone_vel"][:2]
        # First-order launch correction from the observed state at the end
        # of the acceleration phase. Account for residual stance variation.
        dvx = c * vx + s * vy - 1.173154
        dvy = c * vy - s * vx + .028563
        dw = obs["stone_angvel"][2] + 1.220209
        waist, shoulder, wrist = (obs["joint_vel"][[13, 30, 35]]
                                  - [2.32894, .39198, -2.31906])
        ux = self.vx + .67*dvx + .43*dvy - .34*dw - .094*waist - .188*shoulder - .074*wrist
        uy = self.vy - .09*dvx + 1.20*dvy - .05*dw - .035*waist - .078*shoulder - .044*wrist
        spin = self.spin + dw + 1.84*dvy - .21*dvx
        # Match travel distance by interpolating effort separately for each
        # steering angle. Refine the speed with the predicted stopping error.
        ice = obs["ice_conditions"]
        tx, ty = obs["target_button"]
        gx, gy = obs["guard_pos"][:2]
        px, py = obs["stone_pos"][:2]
        brake = ice[0] * 9.81
        speeds = np.hypot(ux, uy)
        desired = np.sqrt(2 * brake * (tx - px - .0555))
        for iteration in range(2):
            lo = np.clip((speeds < desired).sum(axis=0) - 1, 0, len(_EFFORT) - 2)
            i, j = (lo, self.rows), (lo + 1, self.rows)
            t = np.clip((desired - speeds[i]) / (speeds[j] - speeds[i]), 0., 1.)
            # Within 1% of a measured effort, use that calibration directly.
            t = np.where(t < .01, 0., np.where(t > .99, 1., t))
            effort = _EFFORT[lo] + t * (_EFFORT[lo + 1] - _EFFORT[lo])
            u = ux[i] + t * (ux[j] - ux[i])
            v = uy[i] + t * (uy[j] - uy[i])
            wx, wy = c * u - s * v, s * u + c * v
            # Travel from this observation to the free-glide sample.
            x = px + .010 * vx + .030 * wx
            y = py + .010 * vy + .030 * wy
            omega = spin - .3 * (effort - _EFFORT[2])
            fx, fy, lane = _glide(x, y, wx, wy, omega, ice, gx)
            if iteration == 0:
                desired = np.hypot(wx, wy) + brake * (tx - fx) / desired

        miss = (fx - tx)**2 + (fy - ty)**2
        # The extra clearance allows for small release and curl errors.
        miss[np.abs(lane - gy) < 2 * .145 + .04] += 10
        best = np.argmin(miss)
        return effort[best], self.steer[best]

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        frame = self.tick - self.start
        self.tick += 1
        action = self.helper.stand_action.copy()
        if frame < 0 or frame >= 22:
            action[43] = float(frame >= 22)
            return action

        if frame == 0:
            q = obs["root_quat"]
            # Difference from the reference heading after settling.
            self.yaw = 2 * math.atan2(q[3], q[0]) + .00041694

        # Waist yaw, roll, pitch and right shoulder pitch, roll, yaw, wrist roll.
        joints = [12, 13, 14, 29, 30, 31, 33]
        if frame < 5:
            action[joints] += [0, -.09, 0, 0, -.05, -.045, 0]
        elif frame < 9:
            action[joints] += [0, .175, -.05, -.255, 0, -.15, 0]
        else:
            if frame == 9:
                power, steer = self._aim(obs)
                self.finish = np.array([steer, .175 + power, -.05, -.255,
                                        .62 * power, -.15 + .8 * steer, -.6 * steer])
            # Follow through on release, then ease back to a balanced stance.
            action[joints] += self.finish * min(1., (22 - frame) / 12.)
            action[43] = float(frame >= 10)
        return np.clip(action, self.helper.low, self.helper.high)
