"""Track a public hurdles demonstration using time-varying linear feedback.

The reference motion and gains are trained offline in scripts/fit_hurdles.py.
The same controller runs against all start times and initial poses.
"""

from __future__ import annotations

import hashlib
import math
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from olympics.sdk import AthletePolicy

# The Harbor solution embeds the identical weights to keep policy.py portable.
_WEIGHTS: bytes | None = None
_WEIGHT_DIGEST = "1bf703ba2507da507fe1aa7264b5a7b74b4ff23a22d2cf8649c19856c689c2a9"


def _weights() -> bytes:
    if _WEIGHTS is None:
        data = Path(__file__).with_name("tracking.npz").read_bytes()
    else:
        data = b64decode(_WEIGHTS, validate=True)
    if hashlib.sha256(data).hexdigest() != _WEIGHT_DIGEST:
        raise ValueError("Hurdles controller coefficients failed their checksum")
    return data


class ReferencePolicy(AthletePolicy):
    """Follow joint targets and correct pose and velocity errors at 50 Hz."""

    name = "hurdles_110m_reference"

    def reset(self, meta: dict[str, Any]) -> None:
        with np.load(BytesIO(_weights()), allow_pickle=False) as data:
            self._target = data["ctrl"]
            self._reference = data["x"]
            self._start = int(data["start"])
            self._gain, self._limit, self._yaw_weight = data["feedback"]
            # The other channels retain their demonstrated targets.
            self._feedback = np.zeros((len(self._target), 43, 98))
            self._feedback[:, :29] = data["gains"].astype(float) * (float(data["extent"]) / 32767)
        self._low = np.asarray(meta["action_low"])
        self._high = np.asarray(meta["action_high"])
        self._step = 0
        self._offset: np.ndarray | None = None
        self._error = np.empty(98)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self._offset is None:
            self._offset = obs["root_pos"][:2] - self._reference[0, :2]
        # Complete the crouch. For a late signal, repeat its final frame until
        # the gun fires. Keep using feedback even during this stationary phase.
        i = self._step
        if i == self._start and not obs["gun_fired"][0]:
            i -= 1
        self._step = min(i + 1, len(self._target) - 1)
        # Once the pelvis has fallen below the running envelope, stop driving
        # the legs into the track. Measured angles retain servo damping.
        if obs["root_pos"][2] < 0.56 and obs["root_linvel"][2] < 0.0:
            return np.clip(obs["joint_pos"], self._low, self._high)

        ref = self._reference[i]
        error = self._error
        error[:3] = obs["root_pos"] - ref[:3]
        error[:2] -= self._offset
        # The state contains four quaternion components but its tangent
        # vector uses three local rotation coordinates, matching MuJoCo.
        mujoco.mju_subQuat(error[3:6], obs["root_quat"], ref[3:7])
        error[5] *= self._yaw_weight
        error[6:49] = obs["joint_pos"] - ref[7:50]
        error[49:52] = obs["root_linvel"] - ref[50:53]
        error[52:55] = obs["root_angvel"] - ref[53:56]
        error[55:] = obs["joint_vel"] - ref[56:]
        correction = self._gain * (self._feedback[i] @ error)
        # At the approach to the third hurdle, give a runner who has
        # drifted away from the demonstrated stride more recovery authority.
        limit = self._limit
        if ref[0] >= 10.25:
            roll, pitch, yaw = error[3:6]
            # A 0.5 m lever converts horizontal position error to radians.
            deviation = math.sqrt(roll * roll + pitch * pitch + 0.25 * yaw**2 + 4 * error[0]**2)
            blend = max(0.0, min(1.0, (deviation - 0.08) / 0.05))
            blend = blend * blend * (3.0 - 2.0 * blend)
            limit += (0.12 - limit) * blend
        action = self._target[i] - np.clip(correction, -limit, limit)
        return np.clip(action, self._low, self._high)
