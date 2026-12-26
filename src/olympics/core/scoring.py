"""World Athletics style normalized scoring & medal grading for OlympicBench."""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict
from functools import lru_cache
from typing import Any

import numpy as np

from olympics.core.base_event import AttemptResult, EventMeta, EventResult
from olympics.core.serialization import sanitize_json

DNF_MAX_POINTS = 350.0  # Strictly below Bronze (400 pts) and Silver pass gate (650 pts)
QUALIFICATION_REVISION = "best-of-five-v1"
QUALIFICATION_ATTEMPTS = 5
MIN_VALID_ATTEMPTS = 1
PASS_POINTS_THRESHOLD = 650.0
REPEAT_SILVER_ATTEMPTS = 3


def event_result_dict(result: EventResult) -> dict[str, Any]:
    """Preserve finite marks and encode missing timed results as JSON null."""
    return sanitize_json(asdict(result))


def _eligible(result: EventResult, min_valid: int) -> bool:
    """A diagnostic run on a short or repeated seed list cannot earn a pass."""
    return (
        result.total_attempts == len(result.attempts) == QUALIFICATION_ATTEMPTS
        and len({a.seed for a in result.attempts}) == QUALIFICATION_ATTEMPTS
        and all(a.integrity_ok and not a.integrity_errors for a in result.attempts)
        and sum(a.valid for a in result.attempts) == result.valid_attempts >= min_valid
    )


def passes_event(
    result: EventResult,
    min_valid: int = MIN_VALID_ATTEMPTS,
    threshold: float = PASS_POINTS_THRESHOLD,
) -> bool:
    """One valid silver mark suffices. All five attempts must pass integrity checks."""
    return (
        result.medal in {"SILVER", "GOLD", "WORLD_RECORD"}
        and result.normalized_score >= threshold
        and _eligible(result, min_valid)
    )


@lru_cache
def _log_curvature(ratio: float) -> float:
    """Solve k/log(1+k) = ratio so the slope at gold matches the previous segment."""
    if ratio <= 1.0:
        return 0.0
    lo, hi = 0.0, 2.0 * ratio**2
    for _ in range(52):
        mid = (lo + hi) / 2
        if mid < ratio * math.log1p(mid):
            lo = mid
        else:
            hi = mid
    return hi


def _above_gold(gain: float, span: float, silver_to_gold: float) -> float:
    # Concave when the 1000-point target is distant. Keep a linear segment
    # for short spans where there is no drop in marginal points at gold.
    k = _log_curvature(200.0 * span / (150.0 * silver_to_gold))
    fraction = gain / span
    if k > 0:
        fraction = math.log1p(k * fraction) / math.log1p(k)
    return min(1200.0, 850.0 + 150.0 * fraction)


def compute_normalized_score(
    raw_score: float,
    meta: EventMeta,
    valid: bool,
    partial_progress: float = 0.0,
) -> float:
    """Map a raw physical score (meters or seconds) to [0, 1200] Olympics points.

    Anchor calibration:
      - Invalid / zero performance -> 0 pts (or up to 350 pts DNF partial-progress credit)
      - Bronze threshold -> 400 pts
      - Silver threshold -> 650 pts
      - Gold threshold -> 850 pts
      - Benchmark anchor -> 1000 pts (extrapolates smoothly up to 1200)
    """
    if not valid:
        prog = float(np.clip(partial_progress, 0.0, 1.0))
        if prog > 0.0:
            return round(min(DNF_MAX_POINTS, prog * DNF_MAX_POINTS), 2)
        return 0.0

    b = meta.bronze_threshold
    s = meta.silver_threshold
    g = meta.gold_threshold
    wr = meta.world_record_anchor

    if not math.isfinite(raw_score) or raw_score <= 0.0:
        return 0.0
    direction = 1.0 if meta.higher_is_better else -1.0
    gain = direction * (raw_score - g)
    if gain >= 0.0:
        return _above_gold(gain, direction * (wr - g), direction * (g - s))

    # Preserve zero-based scoring for field events. A valid timed finish
    # always outranks the maximum partial credit, even after rounding.
    if meta.higher_is_better:
        first = (0.0, DNF_MAX_POINTS + 1.0 if meta.event_id == "freestyle_skiing" else 0.0)
    else:
        first = (max(meta.max_episode_seconds, b * 1.6), DNF_MAX_POINTS + 1.0)
        if raw_score >= first[0]:
            return first[1]
    anchors = [first, (b, 400.0), (s, 650.0), (g, 850.0)]
    for (x0, y0), (x1, y1) in itertools.pairwise(anchors):
        if direction * (raw_score - x1) <= 0:
            return y0 + (raw_score - x0) / (x1 - x0) * (y1 - y0)
    raise ValueError(f"Invalid medal anchors for {meta.event_id}")


def compute_medal(raw_score: float, meta: EventMeta, valid: bool) -> str:
    if not valid or not math.isfinite(raw_score) or raw_score <= 0.0:
        return "NONE"
    if meta.higher_is_better:
        if raw_score >= meta.world_record_anchor:
            return "WORLD_RECORD"
        if raw_score >= meta.gold_threshold:
            return "GOLD"
        if raw_score >= meta.silver_threshold:
            return "SILVER"
        if raw_score >= meta.bronze_threshold:
            return "BRONZE"
        return "PARTICIPANT"
    else:
        if raw_score <= meta.world_record_anchor:
            return "WORLD_RECORD"
        if raw_score <= meta.gold_threshold:
            return "GOLD"
        if raw_score <= meta.silver_threshold:
            return "SILVER"
        if raw_score <= meta.bronze_threshold:
            return "BRONZE"
        return "PARTICIPANT"


def attempt_points(attempt: AttemptResult, meta: EventMeta) -> float:
    """Include DNF progress but award no points for an integrity failure."""
    if not attempt.integrity_ok or attempt.integrity_errors:
        return 0.0
    return compute_normalized_score(attempt.raw_score, meta, attempt.valid, attempt.partial_progress)


def qualification_metrics(result: EventResult, meta: EventMeta) -> dict[str, bool | int]:
    """Report independent comparisons without changing the best-of-five reward.

    Count medals from raw marks so display rounding never creates an extra
    qualifying attempt. The mean includes every attempt, including DNFs.
    """
    if result.event_id != meta.event_id:
        raise ValueError("Mismatched event and qualification thresholds")
    medals = [
        compute_medal(a.raw_score, meta, a.valid)
        for a in result.attempts
        if a.integrity_ok and not a.integrity_errors
    ]
    gold = sum(m in {"GOLD", "WORLD_RECORD"} for m in medals)
    silver = gold + medals.count("SILVER")
    eligible = _eligible(result, MIN_VALID_ATTEMPTS)
    total = math.fsum(attempt_points(a, meta) for a in result.attempts)
    return {
        "passed": passes_event(result),
        "silver_attempts": silver,
        "gold_attempts": gold,
        "passes_mean": eligible and total >= QUALIFICATION_ATTEMPTS * PASS_POINTS_THRESHOLD,
        "passes_repeated": eligible and silver >= REPEAT_SILVER_ATTEMPTS,
        "passes_gold": eligible and gold >= 1,
        "passes_three_valid": passes_event(result, min_valid=3),
    }


def aggregate_event_attempts(
    meta: EventMeta,
    policy_name: str,
    attempts: list[AttemptResult],
) -> EventResult:
    valid_attempts = [
        a for a in attempts if a.valid and a.integrity_ok and not a.integrity_errors
    ]
    per_attempt_pts = [attempt_points(a, meta) for a in attempts]
    mean_norm = round(float(np.mean(per_attempt_pts)), 2) if per_attempt_pts else 0.0
    std_norm = round(float(np.std(per_attempt_pts)), 2) if per_attempt_pts else 0.0

    cot_vals = [
        float(a.metrics["cost_of_transport"])
        for a in valid_attempts
        if isinstance(a.metrics.get("cost_of_transport"), (int, float))
        and np.isfinite(a.metrics["cost_of_transport"])
    ]
    mean_cot = round(float(np.mean(cot_vals)), 3) if cot_vals else None

    if not valid_attempts:
        best_raw = 0.0 if meta.higher_is_better else float("inf")
        dnf_pts = max(per_attempt_pts, default=0.0)
        return EventResult(
            event_id=meta.event_id,
            policy_name=policy_name,
            attempts=attempts,
            best_raw_score=best_raw,
            normalized_score=round(dnf_pts, 2),
            medal="NONE",
            valid_attempts=0,
            total_attempts=len(attempts),
            mean_raw_score=None,
            std_raw_score=None,
            mean_normalized_score=mean_norm,
            std_normalized_score=std_norm,
            mean_cost_of_transport=mean_cot,
        )

    raw_vals = [float(a.raw_score) for a in valid_attempts]
    best_raw = max(raw_vals) if meta.higher_is_better else min(raw_vals)
    mean_raw = round(float(np.mean(raw_vals)), 4)
    std_raw = round(float(np.std(raw_vals)), 4)

    pts = compute_normalized_score(best_raw, meta, valid=True)
    medal = compute_medal(best_raw, meta, valid=True)
    return EventResult(
        event_id=meta.event_id,
        policy_name=policy_name,
        attempts=attempts,
        best_raw_score=best_raw,
        normalized_score=round(pts, 2),
        medal=medal,
        valid_attempts=len(valid_attempts),
        total_attempts=len(attempts),
        mean_raw_score=mean_raw,
        std_raw_score=std_raw,
        mean_normalized_score=mean_norm,
        std_normalized_score=std_norm,
        mean_cost_of_transport=mean_cot,
    )
