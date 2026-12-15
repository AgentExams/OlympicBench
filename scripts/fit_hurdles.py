"""Fit a time-varying feedback controller around a successful public hurdles demonstration.

This is an offline tool. Policy execution requires neither a simulator instance
nor finite differences. Rebuild on the training platform with
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python scripts/fit_hurdles.py OUTPUT.npz
and compare the digest before updating the embedded controller.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np

from olympics.core.registry import make_event
from olympics.core.robot_loader import g1_joint_indices
from olympics.events.hurdles_110m.baselines.stride_policy import StridePolicy

# LQR state cost, in order: root translation and orientation, legs/waist,
# upper body, then the corresponding four groups of velocities.
POSITION_COSTS = (29.038316, 3.611804, 1.408878, 0.3 * 1.408878)
VELOCITY_COSTS = (0.036609, 0.005974, 0.000362, 0.3 * 0.000362)
EFFORT_COST = 8.02223
FEEDBACK_ROWS = 29
GAIN_BOUND = 2.5
FEEDBACK = (0.95, 0.09, 0.872154)  # scale, correction limit (rad), yaw weight
FD_EPS = 1e-6
OUTLIER_LIMIT = 480.0


def demonstration():
    """Record the state *before* each target, including the pre-gun stance."""
    event = make_event("hurdles_110m", sensor_config="standard")
    policy = StridePolicy()
    frames, states, controls = [], [], []
    start = None
    try:
        obs, meta = event.reset(seed=101)
        policy.reset(meta)
        m, d = event.model, event.data
        pos, vel = g1_joint_indices(m)
        while True:
            if start is None and obs["gun_fired"][0]:
                start = len(controls)
            command = policy.act(obs)
            frames.append((d.time, d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy()))
            states.append(np.r_[d.qpos[:7], d.qpos[pos], d.qvel[:6], d.qvel[vel]])
            controls.append(command.copy())
            obs, done, _ = event.step(command)
            if done:
                break
        result = event.finalize()
        if not result.valid or result.metrics["hurdles_cleared"] != 5 or start is None:
            raise RuntimeError("The demonstration must finish without knocking down a hurdle")
        return frames, np.asarray(states), np.asarray(controls), start
    finally:
        event.close()


def linearize(frames, controls):
    """Compose the ten 2 ms dynamics derivatives for one held 20 ms command."""
    event = make_event("hurdles_110m", sensor_config="standard")
    try:
        event.reset()
        m, d = event.model, event.data
        _, joints = g1_joint_indices(m)
        # Each joint has a one-dimensional tangent. The root quaternion
        # contributes three rotations. Hurdle DOFs are not policy inputs.
        indices = np.r_[0:6, joints]
        state = np.r_[indices, m.nv + indices]
        if m.na or len(state) != 98 or m.nu != 43:
            raise ValueError("Expected G1 position servos and 49 robot DOFs")
        a = np.empty((2 * m.nv, 2 * m.nv))
        b = np.empty((2 * m.nv, m.nu))
        transitions, inputs = [], []
        for frame, ctrl in zip(frames, controls, strict=True):
            d.time, d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = frame
            d.ctrl[:] = ctrl
            f = np.eye(len(state))
            g = np.zeros((len(state), m.nu))
            for _ in range(event.n_substeps):
                mujoco.mjd_transitionFD(m, d, FD_EPS, False, a, b, None, None)
                # The demonstrated trajectory has no contact with the hurdles,
                # so their dynamics are independent throughout the stride.
                robot = a[state[:, None], state]
                f = robot @ f
                g = robot @ g + b[state]
                mujoco.mj_step(m, d)
            transitions.append(f)
            inputs.append(g)
        return np.asarray(transitions), np.asarray(inputs)
    finally:
        event.close()


def fit_feedback(transitions, inputs):
    """Solve the finite-horizon Riccati recursion and quantize the gains."""
    a, b = transitions.copy(), inputs.copy()
    # A contact change within the finite difference can cause discontinuous
    # derivatives. Interpolate affected intervals from the original neighbors.
    spikes = np.flatnonzero(np.abs(transitions).max(axis=(1, 2)) > OUTLIER_LIMIT)
    for i in spikes:
        if i == 0 or i == len(a) - 1:
            raise ValueError("Cannot interpolate a derivative at the trajectory boundary")
        a[i] = 0.5 * (transitions[i - 1] + transitions[i + 1])
        b[i] = 0.5 * (inputs[i - 1] + inputs[i + 1])
    b = b[:, :, np.arange(FEEDBACK_ROWS)]
    sizes = (3, 3, 15, 28)
    q = np.diag(np.repeat(POSITION_COSTS + VELOCITY_COSTS, sizes + sizes))
    r = EFFORT_COST * np.eye(FEEDBACK_ROWS)
    cost = 10.0 * q
    gains = np.empty((len(a), FEEDBACK_ROWS, q.shape[0]))
    for i in reversed(range(len(a))):
        bt = b[i].T @ cost
        gains[i] = np.linalg.solve(r + bt @ b[i], bt @ a[i])
        cost = q + a[i].T @ cost @ (a[i] - b[i] @ gains[i])
        cost = 0.5 * (cost + cost.T)
    if not np.isfinite(gains).all():
        raise ValueError("Non-finite feedback gains")
    gains /= np.maximum(1.0, np.abs(gains).max(axis=2, keepdims=True) / GAIN_BOUND)
    return np.rint(gains * (32767.0 / GAIN_BOUND)).astype("<i2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New file for the trained controller weights")
    args = parser.parse_args()
    if os.environ.get("OLYMPICS_SEED_SALT"):
        parser.error("Unset OLYMPICS_SEED_SALT for the public demonstration")
    if args.output.exists():
        parser.error("Use a new output file to avoid replacing a validated policy")
    frames, states, controls, start = demonstration()
    gains = fit_feedback(*linearize(frames, controls))
    with args.output.open("xb") as out:
        np.savez_compressed(
            out, ctrl=controls, x=states, feedback=FEEDBACK, start=start, extent=GAIN_BOUND, gains=gains
        )
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
