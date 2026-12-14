"""Reproduce nonzero-seed contact failures from Linux run 49351896494."""

import pytest

from olympics.core.registry import make_event
from olympics.core.runner import load_policy_from_spec, run_attempt


@pytest.mark.parametrize(
    ("event_id", "seed"),
    [("hurdles_110m", 118499144), ("sprint_100m", 889840029), ("ski_jumping", 1370394368)],
)
def test_hard_landing_respects_contact_limit(event_id, seed):
    event = make_event(event_id)
    policy = load_policy_from_spec(
        f"olympics.events.{event_id}.baselines.reference_policy:ReferencePolicy"
    )
    result = run_attempt(event, policy, seed)
    assert result.integrity_ok, result.integrity_errors
    assert result.metrics["max_rigid_penetration_mm"] <= 65
    # A real fall still ends the race without a valid mark.
    if not result.valid:
        assert result.fouls
    if event_id == "ski_jumping":
        assert event.first_landing_time is not None
        assert event.data.time - event.first_landing_time >= 0.60 - 1e-9
