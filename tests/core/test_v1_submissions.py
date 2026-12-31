"""The archived grades must be usable by strict JSON consumers."""

import json
from pathlib import Path

import pytest

SUBMISSIONS = Path(__file__).resolve().parents[2] / "submissions"


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant {token}")


def test_submission_json_is_strict() -> None:
    paths = sorted(SUBMISSIONS.rglob("*.json"))
    assert paths
    for path in paths:
        try:
            json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        except ValueError as exc:
            pytest.fail(f"{path.relative_to(SUBMISSIONS)}: {exc}")


def test_archived_grades_agree_on_missing_times() -> None:
    for policy in SUBMISSIONS.glob("*/*/policy.py"):
        directory = policy.parent
        review = json.loads((directory / "review.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        reward = json.loads((directory / "reward.json").read_text())
        assert metrics == review["metrics"], directory
        assert reward == {key: metrics[key] for key in ("reward", "normalized_score")}, directory
        if "result" not in review:
            # The development verifier records no attempts when the policy fails to load.
            assert metrics["valid_attempts"] == 0 and metrics["reward"] == 0.0, directory
            continue
        result = review["result"]
        assert result["best_raw_score"] == metrics["raw_score"], directory
        if metrics["unit"] == "s":
            attempts = result["attempts"]
            for attempt in attempts:
                assert (attempt["raw_score"] is not None) == attempt["valid"], directory
            times = [a["raw_score"] for a in attempts if a["valid"]]
            assert result["best_raw_score"] == min(times, default=None), directory
