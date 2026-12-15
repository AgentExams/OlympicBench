"""Harbor / Terminal-Bench 4.0 isolated verifier for freestyle_skiing."""

from __future__ import annotations

import json
import os
from pathlib import Path

from olympics.core.base_event import derive_salted_seed
from olympics.core.receipts import file_digest, grade_inputs, outcome_digest
from olympics.core.registry import get_event_class
from olympics.core.runner import evaluate_event
from olympics.core.scoring import QUALIFICATION_REVISION, event_result_dict, qualification_metrics
from olympics.core.serialization import sanitize_json

EVENT_ID = "freestyle_skiing"
DEFAULT_EVAL_SEEDS = [0, 101, 202, 303, 404]
MIN_VALID_ATTEMPTS = 1
PASS_POINTS_THRESHOLD = 650.0


def _resolve_eval_seeds() -> list[int]:
    raw = os.environ.get("OLYMPICS_EVAL_SEEDS", "").strip()
    if not raw:
        return list(DEFAULT_EVAL_SEEDS)
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def main() -> int:
    eval_seeds = _resolve_eval_seeds()
    app_dir = Path(os.environ.get("OLYMPICS_APP_DIR", "/app"))
    out_dir = Path(os.environ.get("OLYMPICS_VERIFIER_OUT", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)
    criteria = {
        "qualification_revision": QUALIFICATION_REVISION,
        "min_valid_attempts": MIN_VALID_ATTEMPTS,
        "pass_points_threshold": PASS_POINTS_THRESHOLD,
    }

    policy_file = app_dir / "policy.py"
    if policy_file.is_symlink() or not policy_file.is_file():
        metrics = {
            **criteria,
            "event_id": EVENT_ID,
            "eligible": False,
            "success": False,
            "reward": 0.0,
            "normalized_score": 0.0,
            "mean_normalized_score": 0.0,
            "std_normalized_score": 0.0,
            "raw_score": 0.0 if True else None,
            "mean_raw_score": None,
            "std_raw_score": None,
            "mean_cost_of_transport": None,
            "medal": "NONE",
            "valid_attempts": 0,
            "total_attempts": len(eval_seeds),
            "detail": f"Missing or invalid deliverable: {policy_file}",
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        (out_dir / "instance_details.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        (out_dir / "review.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        (out_dir / "reward.json").write_text(json.dumps({"reward": 0.0, "normalized_score": 0.0}, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False))
        return 0

    try:
        provenance = grade_inputs(EVENT_ID, policy_file, Path(__file__))
        res = evaluate_event(
            EVENT_ID,
            f"{policy_file.resolve()}:SubmittedPolicy",
            seeds=eval_seeds,
            isolated=True,
            max_workers=1,
        )
        if policy_file.is_symlink() or file_digest(policy_file) != provenance["policy_sha256"]:
            raise ValueError("Policy changed during evaluation")
        if [a.seed for a in res.attempts] != eval_seeds:
            raise ValueError("Attempt order differs from the requested schedule")
        meta = get_event_class(EVENT_ID).META
        if len({derive_salted_seed(s, meta.nominal_seed) for s in eval_seeds}) != len(eval_seeds):
            raise ValueError("Evaluation seeds must be distinct after salting")
        all_integrity_ok = all(a.integrity_ok and not a.integrity_errors for a in res.attempts)
        diagnostics = qualification_metrics(res, meta)
        passed = diagnostics["passed"]
        raw_val = res.best_raw_score if (res.valid_attempts > 0) else (0.0 if True else None)
        metrics = {
            **criteria,
            **diagnostics,
            "event_id": EVENT_ID,
            "eligible": True,
            "success": bool(passed),
            "reward": 1.0 if passed else 0.0,
            "normalized_score": round(float(res.normalized_score), 2),
            "mean_normalized_score": round(float(res.mean_normalized_score), 2),
            "std_normalized_score": round(float(res.std_normalized_score), 2),
            "raw_score": raw_val,
            "mean_raw_score": res.mean_raw_score,
            "std_raw_score": res.std_raw_score,
            "mean_cost_of_transport": res.mean_cost_of_transport,
            "unit": "pts",
            "medal": res.medal,
            "valid_attempts": int(res.valid_attempts),
            "total_attempts": int(res.total_attempts),
            "integrity_ok": bool(all_integrity_ok),
        }
        metrics = sanitize_json(metrics)
        review = {"metrics": metrics, "result": event_result_dict(res)}
        provenance["outcome_sha256"] = outcome_digest(review)
        review["provenance"] = provenance
    except Exception as exc:  # noqa: BLE001
        metrics = {
            **criteria,
            "event_id": EVENT_ID,
            "eligible": False,
            "success": False,
            "reward": 0.0,
            "normalized_score": 0.0,
            "mean_normalized_score": 0.0,
            "std_normalized_score": 0.0,
            "raw_score": 0.0 if True else None,
            "mean_raw_score": None,
            "std_raw_score": None,
            "mean_cost_of_transport": None,
            "medal": "NONE",
            "valid_attempts": 0,
            "total_attempts": len(eval_seeds),
            "detail": f"{type(exc).__name__}: {exc}",
        }
        review = {"metrics": metrics}

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str, allow_nan=False) + "\n")
    (out_dir / "instance_details.json").write_text(json.dumps(metrics, indent=2, default=str, allow_nan=False) + "\n")
    (out_dir / "review.json").write_text(json.dumps(review, indent=2, default=str, allow_nan=False) + "\n")
    (out_dir / "reward.json").write_text(
        json.dumps(
            {
                "reward": 1.0 if metrics["success"] else 0.0,
                "normalized_score": float(metrics["normalized_score"]),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(json.dumps(metrics, default=str, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
