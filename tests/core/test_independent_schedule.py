"""Prevent repeated nominal attempts from counting as independent runs."""

import json
import runpy
from pathlib import Path

import pytest

_runner = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/check_robustness.py"))
read_schedule = _runner["read_schedule"]
schedule = _runner["schedule"]

PUBLIC = (0, 101, 202, 303, 404)


def test_builtin_and_external_schedules_keep_order(tmp_path):
    assert read_schedule(None, PUBLIC) == schedule()
    seeds = list(range(150, 100, -1))
    seeds[-1] = 900
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps(seeds))
    assert read_schedule(path, PUBLIC) == seeds


@pytest.mark.parametrize("extra", [0, 101, 49, True, 0.25, -5, 2**31, "500", None])
def test_invalid_schedule(tmp_path, extra):
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps([*range(1, 50), extra]))
    with pytest.raises(ValueError):
        read_schedule(path, PUBLIC)


def test_ci_schedule_is_repeatable_and_disjoint(tmp_path):
    seeds = read_schedule(None, PUBLIC, 123)
    assert seeds == read_schedule(None, PUBLIC, 123)
    assert set(seeds).isdisjoint(read_schedule(None, PUBLIC, 124))
    assert set(seeds).isdisjoint(schedule())
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps([2094328478, *seeds[1:]]))
    with pytest.raises(ValueError, match="salted"):
        read_schedule(path, PUBLIC)


def test_two_linux_draws_are_disjoint_and_match_receipts():
    import hashlib

    first = read_schedule(None, PUBLIC, 49351896494)
    second = read_schedule(None, PUBLIC, 49353916331)
    assert set(first).isdisjoint(second)
    assert set(first + second).isdisjoint(schedule())
    assert {772796419, 1435913519, 304004700, 118499144, 889840029, 1370394368} <= set(first)
    assert 83868710 in second
    for seeds, digest in (
        (first, "b6498a2fd0a2da6dcfb7fdd7f4e8c8b422196eca28b7bfaaa179b7e1bea4dce9"),
        (second, "269c5dfbf9ee8af784ff54504edde73ef3d13337d81fd23d90e652bf1c0945c2"),
    ):
        assert hashlib.sha256((json.dumps(seeds) + "\n").encode()).hexdigest() == digest


def test_reports_best_and_repeatability_per_group(monkeypatch):
    from olympics.core.base_event import AttemptResult
    from olympics.core.registry import get_event_class
    from olympics.core.scoring import QUALIFICATION_REVISION, aggregate_event_attempts

    meta = get_event_class("long_jump").META

    def evaluate(event, policy, *, seeds, **kwargs):
        # The first five have one silver. The next five have five golds.
        attempts = [
            AttemptResult(
                event,
                seed,
                i == 0 or i >= 5,
                meta.silver_threshold if i < 5 else meta.gold_threshold,
                meta.unit,
                True,
            )
            for i, seed in enumerate(seeds)
        ]
        return aggregate_event_attempts(meta, policy, attempts)

    check = _runner["check"]
    monkeypatch.setitem(check.__globals__, "evaluate_event", evaluate)
    result = check("long_jump", workers=1)
    assert result["qualification_revision"] == QUALIFICATION_REVISION
    assert result["qualified_groups"] == 10
    assert result["mean_groups"] == result["repeated_groups"] == 5
    assert result["three_valid_groups"] == result["gold_groups"] == 5
    assert result["valid_attempts"] == result["silver_attempts"] == 30
    assert result["gold_attempts"] == 25
    assert result["batches"][0]["mean_points"] == 130
    assert result["batches"][0]["silver_attempts"] == 1
    assert result["batches"][1]["mean_points"] == 850
    assert result["batches"][1]["silver_attempts"] == 5
