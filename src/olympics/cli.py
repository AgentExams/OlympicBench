"""OlympicBench CLI (`olympics list | eval | verify`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from olympics import __version__
from olympics.core.base_event import EventMeta, derive_salted_seed
from olympics.core.registry import discover_events, get_event_class
from olympics.core.runner import evaluate_event
from olympics.core.scoring import (
    QUALIFICATION_ATTEMPTS,
    QUALIFICATION_REVISION,
    event_result_dict,
    qualification_metrics,
)
from olympics.core.sensor_wrapper import VALID_SENSOR_MODES


def cmd_list(_args: argparse.Namespace) -> int:
    events = discover_events()
    print(f"Discovered {len(events)} Olympic events:")
    for eid, cls in events.items():
        m = cls.META
        direction = "higher↑" if m.higher_is_better else "lower↓"
        print(
            f"  - {eid:16s} | {m.category:10s} | {m.name:20s} | unit={m.unit} ({direction}) | "
            f"B={m.bronze_threshold} S={m.silver_threshold} G={m.gold_threshold}"
        )
    return 0


def _salt_collision(meta: EventMeta, seeds: tuple[int, ...]) -> bool:
    """Reject distinct labels that map to fewer perturbations, as the Harbor grader does."""
    effective = {derive_salted_seed(seed, meta.nominal_seed) for seed in seeds}
    if len(effective) < len(set(seeds)):
        print("Distinct seeds collide after salting. Choose a different schedule or salt.", file=sys.stderr)
        return True
    return False


def cmd_eval(args: argparse.Namespace) -> int:
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    meta = get_event_class(args.event).META
    if _salt_collision(meta, tuple(seeds) if seeds else meta.eval_seeds):
        return 2
    res = evaluate_event(
        event_id=args.event,
        policy=args.policy,
        seeds=seeds,
        isolated=args.isolated,
        video_dir=args.video_dir,
        sensor_mode=args.sensor_mode,
    )
    schedule = tuple(a.seed for a in res.attempts)
    payload = event_result_dict(res)
    payload["qualification_revision"] = QUALIFICATION_REVISION
    payload["diagnostic_only"] = schedule != meta.eval_seeds or len(schedule) != QUALIFICATION_ATTEMPTS
    payload.update(qualification_metrics(res, meta))
    print(json.dumps(payload, indent=2, default=str, allow_nan=False))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    events = discover_events()
    targets = list(events.keys()) if args.event == "all" else [args.event]
    ok = True
    for eid in targets:
        meta = events[eid].META
        if args.full and _salt_collision(meta, meta.eval_seeds):
            return 2
        print(f"=== Verifying {eid} ===")
        base_pkg = f"olympics.events.{eid}.baselines"
        scores = {}
        for tier, cls_name in (
            ("null", "NullPolicy"),
            ("naive", "NaivePolicy"),
            ("reference", "ReferencePolicy"),
        ):
            spec = f"{base_pkg}.{tier}_policy:{cls_name}"
            vid = Path(args.video_dir) / eid if args.video_dir and tier in ("naive", "reference") else None
            res = evaluate_event(
                eid,
                spec,
                seeds=[0] if not args.full else None,
                video_dir=vid,
                sensor_mode=args.sensor_mode,
            )
            scores[tier] = res
            metrics = qualification_metrics(res, meta)
            decision = f"passed={metrics['passed']}" if args.full else "nominal check only"
            print(
                f"  [{tier:9s}] best={res.best_raw_score:8.3f} {meta.unit} | "
                f"pts={res.normalized_score:6.1f} | medal={res.medal:12s} | "
                f"valid={res.valid_attempts}/{res.total_attempts} | "
                f"mean={res.mean_normalized_score:.2f} | "
                f"silver+={metrics['silver_attempts']}/{res.total_attempts} | {decision}"
            )
        if not (scores["reference"].normalized_score > scores["naive"].normalized_score):
            print(f"  [FAIL] {eid}: reference score must exceed naive score!")
            ok = False
        if scores["null"].normalized_score >= scores["naive"].normalized_score and scores["naive"].normalized_score > 0:
            print(f"  [FAIL] {eid}: naive score must exceed null score!")
            ok = False
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="olympics", description="OlympicBench CLI")
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"olympicbench {__version__}",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List all registered Olympic events")
    p_list.set_defaults(func=cmd_list)

    p_eval = sub.add_parser("eval", help="Evaluate a policy on an event")
    p_eval.add_argument("--event", required=True)
    p_eval.add_argument("--policy", required=True, help="module_or_file:ClassName")
    p_eval.add_argument("--seeds", default=None, help="Comma-separated seeds for a diagnostic run")
    p_eval.add_argument("--isolated", action="store_true", help="Run policy in isolated subprocess")
    p_eval.add_argument("--video-dir", default=None)
    p_eval.add_argument(
        "--sensor-mode",
        default=None,
        choices=[*VALID_SENSOR_MODES, "hard", "hard_proprio", "hard_rgbd"],
        help="Sensor realism mode (default: standard or OLYMPICS_SENSOR_MODE env var)",
    )
    p_eval.set_defaults(func=cmd_eval)

    p_ver = sub.add_parser("verify", help="Verify null/naive/reference baselines for event(s)")
    p_ver.add_argument("--event", default="all")
    p_ver.add_argument("--full", action="store_true", help="Run all five seeds and show pass decisions")
    p_ver.add_argument("--video-dir", default=None)
    p_ver.add_argument(
        "--sensor-mode",
        default=None,
        choices=[*VALID_SENSOR_MODES, "hard", "hard_proprio", "hard_rgbd"],
        help="Sensor realism mode (default: standard or OLYMPICS_SENSOR_MODE env var)",
    )
    p_ver.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
