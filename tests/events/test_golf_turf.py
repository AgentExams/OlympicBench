"""Regression checks for the ball–turf interaction with an unchanged carry score."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from olympics.events.golf_drive.event import BALL_RADIUS, GolfDriveEvent
from olympics.events.golf_drive.turf import TURF_TIME_S, apply_turf_losses, normal_damping


def test_turf_damping_uses_downward_speed_and_stays_bounded():
    assert normal_damping(-1.0) == normal_damping(0.0)
    assert 0 < normal_damping(0.0) < normal_damping(12) < normal_damping(30)
    assert normal_damping(100) < 1.0


def test_turf_resistance_is_local_and_dissipative():
    ev = GolfDriveEvent()
    ev.reset(0)
    m, d = ev.model, ev.data
    bid = m.body("golf_ball").id
    ball = d.joint("ball_freejoint")
    ball.qpos[:3] = [3, 1, BALL_RADIUS]
    ball.qpos[3:] = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
    ball.qvel[:] = [18, -5, -2, 3, 47, -2]
    mujoco.mj_forward(m, d)
    before = d.qvel.copy()
    v = np.empty(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, bid, v, 0)
    apply_turf_losses(m, d, bid, 0)
    assert not np.any(d.xfrc_applied)
    apply_turf_losses(m, d, bid, 1600.0)
    applied = d.xfrc_applied[bid]
    assert not np.any(np.delete(d.xfrc_applied, bid, axis=0))
    assert applied[2] == 0
    assert np.dot(applied[:3], v[3:]) < 0
    assert np.dot(applied[3:], v[:3]) < 0
    # A large instantaneous load must never drive the isolated damping
    # impulse past rest or change the state before MuJoCo integrates it.
    assert np.linalg.norm(applied[:3]) * m.opt.timestep <= m.body_mass[bid] * np.linalg.norm(v[3:])
    assert (
        np.linalg.norm(applied[3:]) * m.opt.timestep
        <= m.body_inertia[bid, 0] * np.linalg.norm(v[:3]) + 1e-10
    )
    np.testing.assert_array_equal(d.qvel, before)


@pytest.mark.parametrize("descent", [6, 14, 28])
def test_event_agrees_with_turf_probe_and_keeps_first_mark(monkeypatch, descent):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_golf_turf import Bounce

    class Landing(GolfDriveEvent):
        release = None

        def post_substep(self, m, d):
            super().post_substep(m, d)
            ball = d.joint("ball_freejoint")
            if self.release is None and self.impact_time is not None and ball.qpos[2] > BALL_RADIUS:
                self.release = ball.qvel[[0, 2]].copy()

    ex = Landing()
    ex.reset(0)
    m, d = ex.model, ex.data
    other = m.pair_solref.copy()
    ball = d.joint("ball_freejoint")
    ball.qpos[:3] = [20, 0, BALL_RADIUS - 1e-10]
    ball.qvel[:] = [21, 0, -descent, 0, 0, 0]
    ex.struck = True
    mujoco.mj_forward(m, d)
    ex.step(d.ctrl.copy())
    assert ex.guard.report.ok
    assert ex.impact_pos[0] == pytest.approx(20, abs=0.001)
    assert ex._descent_speed == pytest.approx(descent)
    other[ex._turf_pair] = [TURF_TIME_S, normal_damping(descent)]
    np.testing.assert_allclose(m.pair_solref, other)
    simple = Bounce().measure(21, -descent, 0)
    tighter = Bounce(refinement=2).measure(21, -descent, 0)
    np.testing.assert_allclose(ex.release, simple[:2], atol=0.11)
    np.testing.assert_allclose(simple[:2], tighter[:2], atol=0.20)
    assert simple[5] <= 1 + 1e-9
    assert simple[3] < BALL_RADIUS
    assert ex._max_turf_depth < BALL_RADIUS
    assert 0 < ex.release[0] < 21 and 0 < ex.release[1] < descent
    mark = ex.impact_pos.copy()
    ex.step(d.ctrl.copy())
    np.testing.assert_array_equal(ex.impact_pos, mark)
    ex.reset(0)
    assert ex._descent_speed is None and ex._turf_load == 0 and ex._max_turf_depth == 0


def test_turf_data_rejects_a_different_archive(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_golf_turf import read_data

    path = tmp_path / "fake.zip"
    path.write_bytes(b"unrelated data")
    with pytest.raises(ValueError, match="Resource 2"):
        read_data(path)


def test_club_alignment_responds_to_measured_position_and_speed_only():
    from olympics.events.golf_drive.baselines.reference_policy import _club_alignment

    def observed(sideways, descent):
        return {
            "clubhead_pos": np.array([0.0, sideways, 0.0]),
            "clubhead_vel": np.array([0.0, 0.0, -descent]),
        }

    center = _club_alignment(observed(1.08, 14.7))
    fast = _club_alignment(observed(1.08, 14.8))
    wide = _club_alignment(observed(1.12, 14.7))
    narrow = _club_alignment(observed(1.01, 14.7))
    np.testing.assert_array_equal(center, np.zeros(10))
    np.testing.assert_array_equal(_club_alignment({}), center)
    assert wide[0] < 0 < narrow[0]
    assert np.linalg.norm(fast) > 0
    # Saturation bounds the correction even outside the nominal address envelope.
    for edge, extreme in ((0.9, -3.0), (1.2, 3.0)):
        alignment = _club_alignment(observed(edge, 15.0))
        np.testing.assert_array_equal(alignment, _club_alignment(observed(extreme, 200.0)))
        assert np.isfinite(alignment).all()


def test_alignment_is_frozen_through_impact_and_cleared_on_reset():
    from olympics.events.golf_drive.baselines.reference_policy import ReferencePolicy

    event = GolfDriveEvent()
    obs, meta = event.reset(seed=0)
    policy = ReferencePolicy()

    def act(at, x):
        obs["time"][0] = at
        obs["clubhead_pos"][1] = x
        obs["clubhead_vel"][2] = -14.7
        return policy.act(obs)

    policy.reset(meta)
    first = act(1.18, 1.13)
    next_step = act(1.22, 1.02)
    policy.reset(meta)
    np.testing.assert_array_equal(first, act(1.18, 1.13))
    np.testing.assert_array_equal(next_step, act(1.22, 1.13))
    policy.reset(meta)
    assert not np.allclose(first, act(1.18, 1.02))
    policy.reset(meta)
    assert not np.allclose(first, act(1.18, 1.08))
