"""Repeat a frozen five-attempt evaluation outside the public schedule.

The seed list was generated after the reference controllers were selected.
It is now public and is suitable for regression testing, not a private holdout.
Use --schedule-file to repeat an independently committed 50-seed JSON list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from olympics.core.base_event import derive_salted_seed
from olympics.core.registry import discover_events
from olympics.core.runner import evaluate_event
from olympics.core.scoring import (
    QUALIFICATION_REVISION,
    aggregate_event_attempts,
    attempt_points,
    qualification_metrics,
)
from olympics.core.serialization import sanitize_json


def schedule(label: str = "20261214") -> list[int]:
    return [
        1
        + int.from_bytes(hashlib.sha256(f"OB-independent-{label}/{i}".encode()).digest()[:4], "big")
        % 2_000_000_000
        for i in range(50)
    ]


def read_schedule(
    path: Path | None, public: tuple[int, ...], run_id: int | None = None
) -> list[int]:
    if run_id is not None:
        if path is not None or run_id <= 0:
            raise ValueError("Provide either a schedule file or a positive CI run id")
        seeds = schedule(f"ci-{run_id}")
    else:
        seeds = schedule() if path is None else json.loads(path.read_bytes())
    if not isinstance(seeds, list) or len(seeds) != 50:
        raise ValueError("Expected a JSON array of exactly 50 seeds")
    if any(type(s) is not int or not 0 < s < 2**31 for s in seeds):
        raise ValueError("Seeds must be positive signed 32-bit integers")
    if len(set(seeds)) != 50 or not set(seeds).isdisjoint(public):
        raise ValueError("Use distinct seeds outside the public schedule")
    smoke = {derive_salted_seed(s, salt="ci-smoke-only") for s in public}
    if not smoke.isdisjoint(seeds):
        raise ValueError("Use seeds outside the salted CI schedule")
    return seeds


def check(
    event: str, workers: int, schedule_file: Path | None = None, run_id: int | None = None
) -> dict:
    meta = discover_events()[event].META
    policy = Path(__file__).resolve().parents[1] / "src/olympics/events" / event
    policy /= "baselines/reference_policy.py"
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    seeds = read_schedule(schedule_file, meta.eval_seeds, run_id)
    batches = []
    attempts = []
    for start in range(0, len(seeds), 10):
        result = evaluate_event(
            event,
            f"{policy}:ReferencePolicy",
            seeds=seeds[start : start + 10],
            sensor_mode="standard",
            isolated=True,
            max_workers=workers,
        )
        if [a.seed for a in result.attempts] != seeds[start : start + 10]:
            raise RuntimeError("Attempt order differs from the frozen seed schedule")
        for a in result.attempts:
            attempts.append(
                {
                    "seed": a.seed,
                    "valid": a.valid,
                    "mark": a.raw_score if a.valid else None,
                    "points": round(attempt_points(a, meta), 2),
                    "partial_progress": a.partial_progress,
                    "integrity_ok": a.integrity_ok,
                    "errors": a.integrity_errors,
                    "fouls": [f.code for f in a.fouls],
                    "metrics": sanitize_json(a.metrics),
                }
            )
        for i in (0, 5):
            batch = aggregate_event_attempts(meta, "reference", result.attempts[i : i + 5])
            batches.append(
                {
                    "valid": batch.valid_attempts,
                    "points": batch.normalized_score,
                    "mean_points": batch.mean_normalized_score,
                    **qualification_metrics(batch, meta),
                }
            )
        if digest != hashlib.sha256(policy.read_bytes()).hexdigest():
            raise RuntimeError("Reference policy changed during evaluation")
    return {
        "event": event,
        "qualification_revision": QUALIFICATION_REVISION,
        "schedule_run_id": run_id,
        "valid_attempts": sum(b["valid"] for b in batches),
        "silver_attempts": sum(b["silver_attempts"] for b in batches),
        "gold_attempts": sum(b["gold_attempts"] for b in batches),
        "qualified_groups": sum(batch["passed"] for batch in batches),
        "mean_groups": sum(b["passes_mean"] for b in batches),
        "repeated_groups": sum(b["passes_repeated"] for b in batches),
        "gold_groups": sum(b["passes_gold"] for b in batches),
        "three_valid_groups": sum(b["passes_three_valid"] for b in batches),
        "schedule_sha256": hashlib.sha256((json.dumps(seeds) + "\n").encode()).hexdigest(),
        "policy_sha256": digest,
        "schedule": seeds,
        "batches": batches,
        "attempts": attempts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "event", type=lambda slug: slug.replace("-", "_"), choices=sorted(discover_events())
    )
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ci-run-id", type=int, help="Reproduce a run-specific public schedule")
    group.add_argument(
        "--schedule-file", type=Path, help="JSON list of 50 distinct non-public seeds"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if os.getenv("OLYMPICS_SEED_SALT"):
        parser.error("Unset OLYMPICS_SEED_SALT to reproduce the fixed schedule")
    print(
        json.dumps(
            check(args.event, args.workers, args.schedule_file, args.ci_run_id),
            indent=2,
            allow_nan=False,
        )
    )
