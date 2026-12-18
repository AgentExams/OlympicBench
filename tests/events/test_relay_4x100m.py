"""Boundary and rollout tests for the middle-leg event."""

import numpy as np
import pytest

from olympics.core.runner import run_attempt
from olympics.events.relay_4x100m.baselines.null_policy import NullPolicy
from olympics.events.relay_4x100m.baselines.reference_policy import ReferencePolicy
from olympics.events.relay_4x100m.event import DWELL, TIP, RelayEvent, matched, receiver_motion


def test_receiver():
    assert receiver_motion(-1.0, 2.0, 2.0) == (12.12, 0.0)
    assert receiver_motion(0.5, 2.0, 2.0) == pytest.approx((12.37, 1.0))
    assert receiver_motion(2.0, 2.0, 2.0) == pytest.approx((15.12, 2.0))


def test_reach_and_relative_speed():
    grip = np.array([1.0, 0.2, 0.75])
    zero = np.zeros(3)
    v = np.array([2.0, 0.0, 0.0])
    assert matched(0, grip, grip + TIP, grip, v, v)
    assert not matched(0, grip, grip, grip, v, v)
    assert not matched(0, grip, grip + TIP, grip, v, -v)
    assert not matched(0, grip, grip + TIP, grip + TIP, v, v)
    grip[0] = 12.0
    assert matched(1, grip, grip - 2 * TIP, grip + TIP, v, v)
    assert not matched(1, grip, grip - 2 * TIP, grip + TIP, v, zero)
    grip[0] = 15.25
    assert not matched(1, grip, grip - 2 * TIP, grip + TIP, v, v)


def test_qualifying_streak_and_drop():
    e = RelayEvent()
    _, meta = e.reset(0)
    assert meta["action_dim"] == 45
    e.held = True
    palm = np.array([1.0, 0.3, 0.65])
    e.targets[0] = palm
    e.v_hand = e.speeds[0].copy()
    for _ in range(19):
        e._handoff(palm, palm + TIP, 1.0)
    assert e.stage == 0 and 0.0 < e.contact < DWELL
    e._handoff(palm, palm, 1.0)
    assert e.contact == 0
    for _ in range(20):
        e._handoff(palm, palm + TIP, 1.0)
    assert e.stage == 1
    e.apply_action(e.model, e.data, np.zeros(45))
    assert [f.code for f in e.fouls] == ["DROP"]
    e.close()


def test_null():
    r = run_attempt(RelayEvent(), NullPolicy(), 0)
    assert r.integrity_ok and not r.valid and any(f.code == "MISS_IN" for f in r.fouls)


def test_reference():
    r = run_attempt(RelayEvent(), ReferencePolicy(), 0)
    assert r.valid and r.integrity_ok and r.raw_score <= RelayEvent.META.gold_threshold
    assert len(r.metrics["exchanges"]) == 2
    assert all(x["hold_s"] >= DWELL - 1e-9 for x in r.metrics["exchanges"])
    assert r.metrics["exchanges"][0]["t"] < r.metrics["call_s"] < r.metrics["exchanges"][1]["t"]


def test_bad_actions():
    e = RelayEvent()
    e.reset(0)
    e.step(np.full(45, np.nan))
    assert not e.finalize().integrity_ok


def test_running_controller_does_not_do_handoffs():
    from olympics.events.relay_4x100m.gait import RunningGait

    e = RelayEvent()
    p = RunningGait()
    obs, m = e.reset(0)
    p.reset(m)
    while True:
        a = p.act(obs)
        assert len(a) == 45 and np.all(a[43:] == 0.0)
        obs, done, _ = e.step(a)
        if done:
            break
    r = e.finalize()
    assert r.metrics["max_x"] > 1.5 and not r.valid
    assert r.metrics["stage"] == 0 and any(f.code == "MISS_IN" for f in r.fouls)
    e.close()


def test_outgoing_contact_requires_call_and_release():
    e = RelayEvent()
    e.reset(0)
    e.stage = 1
    palm = np.array([12.0, 0.21, 0.625])
    hip = palm - 2 * TIP
    e.targets[1] = palm + TIP
    e.v_hand = np.zeros(3)
    for _ in range(25):
        e._handoff(palm, hip, 5.0)
    assert e.contact == 0.0
    e.speeds[1, 0] = 1.0
    for _ in range(20):
        e._handoff(palm, hip, 5.0)
    assert e.contact >= DWELL - 1e-9 and e.stage == 1
    e.data.site_xpos[e.palm] = palm
    e.apply_action(e.model, e.data, np.zeros(45))
    assert e.stage == 2 and not e.has_foul()
    e.close()


def test_naive_meets_bronze_only():
    from olympics.events.relay_4x100m.baselines.naive_policy import NaivePolicy

    r = run_attempt(RelayEvent(), NaivePolicy(), 0)
    assert r.valid and r.integrity_ok
    assert RelayEvent.META.silver_threshold < r.raw_score <= RelayEvent.META.bronze_threshold


def test_call_is_latched_and_receiver_starts_from_rest():
    e = RelayEvent()
    e.reset(0)
    call = np.ones(e.action_dim)
    e.apply_action(e.model, e.data, call)
    assert e.call is None
    e.stage = 1
    e.data.time = 2.0
    e.apply_action(e.model, e.data, call)
    e.data.time = 2.25
    e.apply_action(e.model, e.data, call)
    e._update_targets(e.data, 0.0)
    assert e.call == 2.0
    assert e.speeds[1, 0] == pytest.approx(e.acc * 0.25)
    e.close()


def test_relay_export_bundles_only_public_code(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    slug = "olympics-relay-4x100m"
    subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/export_harbor.py"),
            "--event",
            "relay_4x100m",
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    task = tmp_path / slug
    assert (task / "FINGERPRINT.sha256").read_bytes() == (
        repo / "harbor_tasks" / slug / "FINGERPRINT.sha256"
    ).read_bytes()
    env = task / "environment"
    public = env / "relay_4x100m"
    assert {f.name for f in public.iterdir()} == {"__init__.py", "event.py", "gait.py"}
    assert "eval_seeds=(0,)" in (public / "event.py").read_text()
    assert "RunningGait" in (env / "starter_policy.py").read_text()
