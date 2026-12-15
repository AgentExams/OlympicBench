"""Check the Linux smoke run and report the grade separately from test success."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from olympics.core.base_event import derive_salted_seed
from olympics.core.receipts import verify_receipt
from olympics.core.registry import get_event_class
from olympics.core.scoring import (
    MIN_VALID_ATTEMPTS,
    PASS_POINTS_THRESHOLD,
    QUALIFICATION_REVISION,
    REPEAT_SILVER_ATTEMPTS,
    compute_medal,
    compute_normalized_score,
)

SCHEDULES = {"public": "", "salted": "ci-smoke-only"}
SEEDS = [0, 101, 202, 303, 404]
# CI holds the bundled reference to a stronger consistency standard than a submission.
ORACLE_MIN_VALID = 3


def _invalid_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON number in a grading receipt: {token}")


def check_oracle(event: str, schedule: str, directory: Path, silver: float) -> None:
    if not __debug__:
        raise RuntimeError("Oracle checks require Python assertions")
    assert schedule in SCHEDULES and os.getenv("OLYMPICS_SEED_SALT", "") == SCHEDULES[schedule], (
        "Verifier salt does not match the requested schedule"
    )
    event_id = event.replace("-", "_")
    meta = get_event_class(event_id).META
    assert meta.silver_threshold == silver, "Sealed silver threshold differs from checkout"
    payload = (directory / "review.json").read_bytes()
    review = json.loads(payload, parse_constant=_invalid_constant)
    metrics = review["metrics"]
    result = review.get("result", {})
    attempts = result.get("attempts", [])
    # Preserve the schedule and failed attempts in the job log, even on a failed grade.
    report = {
        "schedule": schedule,
        "event": event,
        "review_sha256": hashlib.sha256(payload).hexdigest(),
        "effective_seeds": [derive_salted_seed(s, meta.nominal_seed) for s in SEEDS],
        "silver_threshold": silver,
        "qualification_revision": metrics.get("qualification_revision"),
        "mean_points": metrics["mean_normalized_score"],
        "silver_attempts": metrics.get("silver_attempts"),
        "gold_attempts": metrics.get("gold_attempts"),
        "passes_mean": metrics.get("passes_mean"),
        "passes_gold": metrics.get("passes_gold"),
        "passes_repeated": metrics.get("passes_repeated"),
        "passes_three_valid": metrics.get("passes_three_valid"),
        "reward": metrics["reward"],
        "medal": metrics["medal"],
        "raw_score": metrics["raw_score"],
        "success": metrics["success"],
        "points": metrics["normalized_score"],
        "valid": metrics["valid_attempts"],
        "attempts": [
            {
                "seed": a["seed"],
                "valid": a["valid"],
                "mark": a["raw_score"] if a["valid"] else None,
                "fouls": [f["code"] for f in a["fouls"]],
                "integrity_ok": a["integrity_ok"],
                "integrity_errors": a["integrity_errors"],
                "warnings": a["metrics"].get("integrity_warnings", []),
            }
            for a in attempts
        ],
    }
    print("OLYMPICBENCH_GRADE " + json.dumps(report, allow_nan=False), flush=True)
    assert metrics["qualification_revision"] == QUALIFICATION_REVISION
    assert metrics["min_valid_attempts"] == MIN_VALID_ATTEMPTS == 1
    assert metrics["pass_points_threshold"] == PASS_POINTS_THRESHOLD == 650.0
    assert metrics["eligible"] is True and metrics["integrity_ok"] is True, metrics
    for filename in ("metrics.json", "instance_details.json"):
        assert (
            json.loads((directory / filename).read_bytes(), parse_constant=_invalid_constant)
            == metrics
        ), filename
    assert json.loads(
        (directory / "reward.json").read_bytes(), parse_constant=_invalid_constant
    ) == {
        "reward": metrics["reward"],
        "normalized_score": metrics["normalized_score"],
    }, "reward.json"
    assert metrics["event_id"] == result["event_id"] == event_id
    assert metrics["total_attempts"] == result["total_attempts"] == len(SEEDS)
    assert [a["seed"] for a in attempts] == SEEDS
    marks = []
    scores = []
    for a in attempts:
        assert a["event_id"] == event_id and a["unit"] == metrics["unit"] == meta.unit
        assert a["higher_is_better"] is meta.higher_is_better
        assert a["integrity_ok"] is True and not a["integrity_errors"]
        assert isinstance(a["valid"], bool)
        scores.append(
            compute_normalized_score(a["raw_score"], meta, a["valid"], a["partial_progress"])
        )
        if a["valid"]:
            assert math.isfinite(a["raw_score"]) and not a["fouls"]
            marks.append(a["raw_score"])
    assert len(marks) == result["valid_attempts"] == metrics["valid_attempts"] >= 1, metrics
    medals = [compute_medal(r, meta, valid=True) for r in marks]
    gold = sum(m in {"GOLD", "WORLD_RECORD"} for m in medals)
    silver_count = gold + medals.count("SILVER")
    assert metrics["silver_attempts"] == silver_count
    assert metrics["gold_attempts"] == gold
    assert metrics["passes_gold"] is (gold >= 1)
    assert metrics["passes_repeated"] is (silver_count >= REPEAT_SILVER_ATTEMPTS)
    assert metrics["passes_three_valid"] is (len(marks) >= 3 and silver_count >= 1)
    mean = math.fsum(scores) / len(SEEDS)
    assert metrics["passes_mean"] is (mean >= PASS_POINTS_THRESHOLD)
    assert metrics["mean_normalized_score"] == result["mean_normalized_score"]
    assert abs(mean - metrics["mean_normalized_score"]) <= 0.005000001
    best = (max if meta.higher_is_better else min)(marks)
    assert best == result["best_raw_score"] == metrics["raw_score"]
    assert best >= silver if meta.higher_is_better else best <= silver, metrics
    points = round(compute_normalized_score(best, meta, valid=True), 2)
    assert points == result["normalized_score"] == metrics["normalized_score"] >= 650, metrics
    assert compute_medal(best, meta, valid=True) == result["medal"] == metrics["medal"]
    assert metrics["medal"] in {"SILVER", "GOLD", "WORLD_RECORD"}, metrics
    assert metrics["passed"] is metrics["success"] is True and metrics["reward"] == 1.0, metrics
    assert len(marks) >= ORACLE_MIN_VALID, "Reference policy must retain three valid attempts"
    if event == "golf-drive":
        carries = []
        for a in attempts:
            m = a["metrics"]
            print(
                schedule,
                a["seed"],
                a["valid"],
                m["smash_factor"],
                a["raw_score"],
                m["max_club_ball_penetration_mm"],
                m["max_club_turf_penetration_mm"],
            )
            if a["valid"]:
                assert 0 < m["smash_factor"] <= 1.48
                assert 0 < m["max_club_ball_penetration_mm"] < 5
                assert m["club_ball_contact_steps"] >= 10
                assert m["max_club_turf_penetration_mm"] < 10.0
                assert abs(m["impact_xy"][1]) <= 12
                carries.append(a["raw_score"])
        assert len(carries) == metrics["valid_attempts"]
        assert max(carries) >= 80
        assert any(a["seed"] != 0 and a["valid"] and a["raw_score"] >= 80 for a in attempts)
        return
    if event != "hurdles-110m":
        assert metrics["success"], metrics
        return

    # Both schedules must qualify. At least one public run must clear all bars.
    times = []
    for a in attempts:
        m = a["metrics"]
        print(schedule, a["seed"], a["valid"], m["hurdles_knocked"], a["raw_score"])
        if a["valid"]:
            assert m["hurdles_passed"] == 5
            assert m["knock_penalty_s"] == 1.5 * m["hurdles_knocked"]
            assert abs(a["raw_score"] - m["race_time_s"] - m["knock_penalty_s"]) < 1e-4
            times.append(a["raw_score"])
    assert len(times) == metrics["valid_attempts"]
    assert min(times) <= 16.0
    if schedule == "public":
        assert any(a["valid"] and a["metrics"]["hurdles_cleared"] == 5 for a in attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event")
    parser.add_argument("schedule", choices=SCHEDULES)
    parser.add_argument("--silver", required=True, type=float)
    parser.add_argument("--directory", type=Path, default=Path("/logs/verifier"))
    parser.add_argument(
        "--verify-files",
        nargs=2,
        metavar=("POLICY", "GRADER"),
        type=Path,
        help="Check the review against the exact controller, grader and installed runtime.",
    )
    args = parser.parse_args()
    if args.verify_files:
        review = json.loads((args.directory / "review.json").read_bytes(), parse_constant=_invalid_constant)
        verify_receipt(review, args.event.replace("-", "_"), *args.verify_files)
    check_oracle(args.event, args.schedule, args.directory, args.silver)
