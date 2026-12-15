"""A result must be attributable to a single controller, grader and simulator."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from olympics.core.receipts import (
    grade_inputs,
    outcome_digest,
    runtime_digest,
    verify_receipt,
)


def test_provenance_protects_inputs_and_per_attempt_outcome(tmp_path, monkeypatch):
    policy, grader = tmp_path / "policy.py", tmp_path / "grade.py"
    policy.write_text("return_value = 1")
    grader.write_text("silver = 650")
    monkeypatch.setenv("OLYMPICS_SEED_SALT", "test-private-value")
    record = grade_inputs("long_jump", policy, grader)
    review = {
        "metrics": {"success": True},
        "result": {"attempts": [{"seed": 0, "raw_score": 1.3}]},
    }
    record["outcome_sha256"] = outcome_digest(review)
    review["provenance"] = record
    assert record["salted"] is True
    assert record["run_id"] != grade_inputs("long_jump", policy, grader)["run_id"]
    assert uuid.UUID(record["run_id"]).version == 4
    assert "test-private-value" not in json.dumps(record)
    assert str(tmp_path) not in json.dumps(record)

    def check():
        verify_receipt(review, "long_jump", policy, grader)

    check()
    for path, field in [(policy, "policy_sha256"), (grader, "grader_sha256")]:
        contents = path.read_bytes()
        path.write_bytes(contents + b"\n")
        with pytest.raises(ValueError, match=field):
            check()
        path.write_bytes(contents)
    monkeypatch.delenv("OLYMPICS_SEED_SALT")
    with pytest.raises(ValueError, match="salted"):
        check()
    monkeypatch.setenv("OLYMPICS_SEED_SALT", "test-private-value")
    check()
    review["result"]["attempts"][0]["raw_score"] = 1.2
    with pytest.raises(ValueError, match="outcome_sha256"):
        check()


def test_runtime_fingerprint_covers_only_the_event_runtime(tmp_path: Path):
    modules = (
        "__init__.py",
        "events/__init__.py",
        "sdk/control.py",
        "core/scoring.py",
        "events/long_jump/event.py",
        "events/long_jump/extra.py",
    )
    ignored = (
        "events/long_jump/baselines/reference_policy.py",
        "events/golf_drive/event.py",
        "core/__pycache__/scoring.pyc",
        "README.md",
    )
    for name in (*modules, *ignored):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)
    baseline = runtime_digest("long_jump", tmp_path)
    for name in ignored:
        (tmp_path / name).unlink()
    assert runtime_digest("long_jump", tmp_path) == baseline
    for name in modules:
        path = tmp_path / name
        path.write_text("changed")
        assert runtime_digest("long_jump", tmp_path) != baseline
        path.write_text(name)
    with pytest.raises(ValueError, match="Invalid event"):
        runtime_digest("../other", tmp_path)
