"""First-bounce response for a golf ball landing on grass.

The normal damping and tangential losses approximate high-speed camera measurements
from Biber et al. (2023), Online Resource 2, campaign B (teeing turf).
See scripts/check_golf_turf.py for the calibration and transfer checks.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

# A short contact scale keeps the ball centre above the reference plane
# across the measured range. This numerical setting does not estimate contact duration.
TURF_TIME_S = 0.0015
TURF_FRICTION = 0.04
# Ploughing resistance and spin damping per unit normal impulse per mass (s/m).
TURF_SLIDE_LOSS = 0.0575
TURF_SPIN_LOSS = 0.12


def normal_damping(descent_mps: float) -> float:
    """Estimate a MuJoCo damping ratio from pre-contact vertical speed."""
    return min(0.98, 0.2506 + 0.000654 * max(0.0, descent_mps) ** 2)


def apply_turf_losses(
    model: mujoco.MjModel, data: mujoco.MjData, body: int, normal_load: float
) -> None:
    """Add dissipative grass forces for a free spherical ball.

    The solver supplies normal impulse and sliding friction. Grass deformation
    also resists translation and rotation. Use the previous contact force over
    this step and integrate each decay exponentially to avoid reversing the
    velocity on a large load. No position or velocity is overwritten.
    """
    if normal_load <= 0.0:
        return
    dt = model.opt.timestep
    mass = model.body_mass[body]
    dv = normal_load * dt / mass
    slide = -math.expm1(-TURF_SLIDE_LOSS * dv) * mass / dt
    spin = -math.expm1(-TURF_SPIN_LOSS * dv) * model.body_inertia[body, 0] / dt
    # A free joint stores linear velocity in world axes but angular
    # velocity in local axes. Use the current integrated state here.
    joint = int(model.body_jntadr[body])
    velocity = data.joint(joint).qvel
    omega = np.empty(3)
    mujoco.mju_rotVecQuat(omega, velocity[3:], data.joint(joint).qpos[3:])
    data.xfrc_applied[body, :2] -= slide * velocity[:2]
    data.xfrc_applied[body, 3:] -= spin * omega
