"""The offline check must reject inconsistent verifier output even if it reports success."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from olympics.core.base_event import AttemptResult
from olympics.core.registry import get_event_class
from olympics.core.scoring import (
    QUALIFICATION_REVISION,
    aggregate_event_attempts,
    qualification_metrics,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check_oracle.py"


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    monkeypatch.delenv("OLYMPICS_SEED_SALT", raising=False)
    from check_oracle import check_oracle

    return check_oracle


def _review(event="sprint_100m", mark=15.0, valid=5):
    meta = get_event_class(event).META
    attempts = [
        AttemptResult(event, seed, i < valid, mark, meta.unit, meta.higher_is_better)
        for i, seed in enumerate((0, 101, 202, 303, 404))
    ]
    aggregate = aggregate_event_attempts(meta, "reference", attempts)
    result = asdict(aggregate)
    metrics = {
        **qualification_metrics(aggregate, meta),
        "qualification_revision": QUALIFICATION_REVISION,
        "min_valid_attempts": 1,
        "pass_points_threshold": 650,
        "event_id": event,
        "unit": meta.unit,
        "eligible": True,
        "integrity_ok": True,
        "reward": 1.0,
        "success": True,
        "valid_attempts": valid,
        "total_attempts": 5,
        "medal": result["medal"],
        "normalized_score": result["normalized_score"],
        "mean_normalized_score": result["mean_normalized_score"],
        "raw_score": result["best_raw_score"],
    }
    return {"metrics": metrics, "result": result}


def _write(directory, review):
    metrics = review["metrics"]
    reward = {key: metrics[key] for key in ("reward", "normalized_score")}
    for name, payload in (
        ("review", review),
        ("metrics", metrics),
        ("instance_details", metrics),
        ("reward", reward),
    ):
        (directory / f"{name}.json").write_text(json.dumps(payload))


def test_isolated_cli_from_unrelated_directory(tmp_path):
    _write(tmp_path, _review())
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "sprint-100m",
            "salted",
            "--silver",
            "15",
            "--directory",
            str(tmp_path),
        ],
        check=True,
        cwd=tmp_path,
        env={**os.environ, "OLYMPICS_SEED_SALT": "ci-smoke-only"},
        capture_output=True,
        text=True,
    )
    prefix = "OLYMPICBENCH_GRADE "
    assert proc.stdout.startswith(prefix)
    report = json.loads(proc.stdout.removeprefix(prefix))
    assert report["schedule"] == "salted"
    assert report["effective_seeds"] == [0, 2094328478, 1897899071, 916581846, 1132974931]
    assert (
        report["review_sha256"]
        == hashlib.sha256((tmp_path / "review.json").read_bytes()).hexdigest()
    )
    assert report["success"] and report["valid"] == 5 and report["points"] == 650
    assert report["silver_attempts"] == 5 and report["passes_repeated"]
    assert report["mean_points"] == 650 and report["passes_mean"]
    assert report["gold_attempts"] == 0 and not report["passes_gold"]


@pytest.mark.parametrize("valid", [1, 2])
def test_oracle_keeps_stricter_reference_minimum(tmp_path, checker, valid):
    review = _review(valid=valid)
    assert review["metrics"]["passed"]
    _write(tmp_path, review)
    with pytest.raises(AssertionError, match="three valid attempts"):
        checker("sprint-100m", "public", tmp_path, 15.0)


def test_oracle_recomputes_progress_for_missing_finish_times(tmp_path, checker):
    review = _review(valid=3)
    for attempt in review["result"]["attempts"][3:]:
        attempt["raw_score"] = None
        attempt["partial_progress"] = 0.5
    # Three finishes at 650 plus two 175-point DNFs.
    for block in ("metrics", "result"):
        review[block]["mean_normalized_score"] = 460.0
    _write(tmp_path, review)
    checker("sprint-100m", "public", tmp_path, 15.0)
    review["result"]["attempts"][-1]["partial_progress"] = 0.0
    _write(tmp_path, review)
    with pytest.raises(AssertionError):
        checker("sprint-100m", "public", tmp_path, 15.0)


@pytest.mark.parametrize(
    "key",
    [
        "silver_attempts",
        "gold_attempts",
        "passes_repeated",
        "passes_mean",
        "passes_gold",
        "passes_three_valid",
        "min_valid_attempts",
        "mean_normalized_score",
    ],
)
def test_receipt_recomputes_qualification_comparisons(tmp_path, checker, key):
    review = _review()
    review["metrics"][key] = not review["metrics"][key]
    _write(tmp_path, review)
    with pytest.raises(AssertionError):
        checker("sprint-100m", "public", tmp_path, 15.0)


@pytest.mark.parametrize(
    "change", ["event", "best", "points", "integrity", "salt", "silver", "seeds"]
)
def test_inconsistent_review_is_rejected(tmp_path, checker, change):
    review = _review()
    attempts = review["result"]["attempts"]
    if change == "event":
        attempts[0]["event_id"] = "cycling"
    if change == "best":
        for a in attempts:
            a["raw_score"] = 25.0
    if change == "points":
        review["result"]["normalized_score"] = 0
    if change == "integrity":
        attempts[0]["integrity_errors"] = ["test integrity error"]
    if change == "seeds":
        attempts[1]["seed"] = 0
    _write(tmp_path, review)
    schedule = "salted" if change == "salt" else "public"
    with pytest.raises(AssertionError):
        checker("sprint-100m", schedule, tmp_path, 16.0 if change == "silver" else 15.0)


@pytest.mark.parametrize("filename", ["metrics.json", "instance_details.json", "reward.json"])
def test_other_outputs_must_match(tmp_path, checker, filename):
    _write(tmp_path, _review())
    (tmp_path / filename).write_text('{"reward":0}')
    with pytest.raises(AssertionError, match=filename):
        checker("sprint-100m", "public", tmp_path, 15.0)


def test_nonfinite_attempt_metrics_are_rejected(tmp_path, checker):
    review = _review()
    review["result"]["attempts"][0]["metrics"]["unavailable"] = float("inf")
    _write(tmp_path, review)
    with pytest.raises(ValueError, match="Non-standard JSON number"):
        checker("sprint-100m", "public", tmp_path, 15.0)


@pytest.mark.parametrize("event", ["sprint_100m", "long_jump"])
def test_rounded_silver_without_qualifying_mark_fails(tmp_path, checker, event):
    meta = get_event_class(event).META
    raw = meta.silver_threshold + (-1e-6 if meta.higher_is_better else 1e-6)
    review = _review(event, raw)
    assert review["metrics"]["normalized_score"] == 650
    review["metrics"]["medal"] = review["result"]["medal"] = "SILVER"
    _write(tmp_path, review)
    with pytest.raises(AssertionError):
        checker(event.replace("_", "-"), "public", tmp_path, meta.silver_threshold)
