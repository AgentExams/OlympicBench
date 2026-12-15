"""Verify the current five-seed rule separately from consistency diagnostics."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from olympics.core.base_event import AttemptResult
from olympics.core.receipts import verify_receipt
from olympics.core.registry import discover_events, get_event_class
from olympics.core.scoring import (
    QUALIFICATION_REVISION,
    aggregate_event_attempts,
    event_result_dict,
    passes_event,
    qualification_metrics,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_script(path, source):
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _reject_nonfinite(value):
    pytest.fail(f"Unquoted non-finite JSON number {value}")


def _attempts(meta, marks):
    return [
        AttemptResult(
            meta.event_id,
            seed,
            mark is not None,
            mark if mark is not None else (0.0 if meta.higher_is_better else math.inf),
            meta.unit,
            meta.higher_is_better,
        )
        for seed, mark in zip(meta.eval_seeds, marks, strict=True)
    ]


@pytest.mark.parametrize("event", sorted(discover_events()))
def test_generated_grader_rewards_one_valid_silver_and_checks_all_five(
    event, monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.delenv("OLYMPICS_SEED_SALT", raising=False)
    monkeypatch.delenv("OLYMPICS_EVAL_SEEDS", raising=False)
    monkeypatch.setenv("OLYMPICS_APP_DIR", str(tmp_path))
    monkeypatch.setenv("OLYMPICS_VERIFIER_OUT", str(tmp_path))
    import export_harbor

    cls = get_event_class(event)
    meta = cls.META
    src = ROOT / "src" / "olympics" / "events" / event
    en = export_harbor._render_instruction_en(cls, src)
    zh = export_harbor._render_instruction_zh(cls, src)
    assert "**one valid attempt**" in en and "**一次有效成绩**" in zh
    assert "3/5" not in en + zh
    task = tomllib.loads(export_harbor._render_task_toml(cls))
    assert "one valid Silver+ mark" in task["metadata"]["rank"][0]["label"]
    # Exercise the exact source used to produce tests/grade.py. Only replace
    # the simulator, supplying equivalent trials in both scoring directions.
    verifier = _load_script(tmp_path / "grade.py", export_harbor._render_grade_py(cls))
    (tmp_path / "policy.py").write_text("# synthetic policy\n")
    trials = _attempts(meta, [None, meta.silver_threshold, None, None, None])
    trials[2].partial_progress = 0.5
    trials[3].metrics = {"telemetry": np.array([0.0, math.inf, math.nan])}

    def run(event_id, policy, *, seeds, isolated, max_workers):
        assert event_id == event and seeds == list(meta.eval_seeds)
        assert isolated and max_workers == 1
        return aggregate_event_attempts(meta, policy, trials)

    monkeypatch.setattr(verifier, "evaluate_event", run)

    def grade():
        assert verifier.main() == 0
        metrics = json.loads(
            (tmp_path / "metrics.json").read_bytes(), parse_constant=_reject_nonfinite
        )
        review = json.loads(
            (tmp_path / "review.json").read_bytes(), parse_constant=_reject_nonfinite
        )
        assert metrics == review["metrics"]
        verify_receipt(review, event, tmp_path / "policy.py", tmp_path / "grade.py")
        rows = review["result"]["attempts"]
        assert rows[0]["raw_score"] == (0.0 if meta.higher_is_better else None)
        assert rows[2]["partial_progress"] == 0.5
        assert rows[3]["metrics"]["telemetry"] == [0.0, None, None]
        assert metrics["qualification_revision"] == QUALIFICATION_REVISION
        assert metrics["min_valid_attempts"] == 1
        assert metrics["valid_attempts"] == 1
        assert metrics["reward"] == json.loads((tmp_path / "reward.json").read_bytes())["reward"]
        return metrics

    result = grade()
    assert result["reward"] == 1.0 and result["success"] and result["passed"]
    assert result["silver_attempts"] == 1 and result["gold_attempts"] == 0
    assert result["mean_normalized_score"] == 165.0
    assert not any(
        result[key]
        for key in ("passes_mean", "passes_gold", "passes_repeated", "passes_three_valid")
    )

    trials[-1].integrity_ok = False
    trials[-1].integrity_errors.append("test failure in a different attempt")
    failed = grade()
    assert failed["silver_attempts"] == 1 and not failed["integrity_ok"]
    assert failed["reward"] == 0.0 and not failed["success"] and not failed["passed"]


@pytest.mark.parametrize("event", ["sprint_100m", "long_jump"])
def test_public_preview_and_result_dict_preserve_dnf_progress(event, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_harbor

    preview = _load_script(tmp_path / "public_eval.py", export_harbor._render_public_eval(event))
    meta = get_event_class(event).META
    attempt = _attempts(meta, [None] * 5)[0]
    attempt.partial_progress = 0.75
    result = aggregate_event_attempts(meta, "dnf", [attempt])
    monkeypatch.setattr(preview, "evaluate_event", lambda *args, **kwargs: result)
    monkeypatch.setattr(sys, "argv", ["public_eval.py", "test.py"])
    assert preview.main() == 0
    payload = json.loads(capsys.readouterr().out, parse_constant=_reject_nonfinite)
    assert payload == event_result_dict(result)
    assert payload["normalized_score"] == 262.5
    assert payload["attempts"][0]["partial_progress"] == 0.75
    assert payload["best_raw_score"] == (0.0 if meta.higher_is_better else None)
    assert payload["attempts"][0]["raw_score"] == payload["best_raw_score"]
    assert (
        result.best_raw_score == attempt.raw_score == (0.0 if meta.higher_is_better else math.inf)
    )


@pytest.mark.parametrize("event", ["sprint_100m", "long_jump"])
def test_diagnostics_distinguish_repeated_marks_from_valid_attempts(event):
    meta = get_event_class(event).META
    gold, silver, bronze = meta.gold_threshold, meta.silver_threshold, meta.bronze_threshold
    trials = _attempts(meta, [gold, silver, bronze, None, None])
    batch = aggregate_event_attempts(meta, "mixed", trials)
    assert qualification_metrics(batch, meta) == {
        "passed": True,
        "silver_attempts": 2,
        "gold_attempts": 1,
        "passes_mean": False,
        "passes_repeated": False,
        "passes_gold": True,
        "passes_three_valid": True,
    }
    trials[2].raw_score = silver
    batch = aggregate_event_attempts(meta, "mixed", trials)
    stats = qualification_metrics(batch, meta)
    assert stats["passes_repeated"] and not stats["passes_mean"]
    trials[-1].integrity_ok = False
    failed = qualification_metrics(aggregate_event_attempts(meta, "mixed", trials), meta)
    assert failed["silver_attempts"] == 3
    assert not any(v for k, v in failed.items() if k.startswith("pass"))


@pytest.mark.parametrize("event", ["sprint_100m", "long_jump"])
def test_mean_and_gold_use_unrounded_thresholds(event):
    meta = get_event_class(event).META
    miss = -1e-6 if meta.higher_is_better else 1e-6
    trials = _attempts(meta, [meta.silver_threshold] * 5)
    batch = aggregate_event_attempts(meta, "exact", trials)
    assert qualification_metrics(batch, meta)["passes_mean"]
    trials[-1].raw_score += miss
    batch = aggregate_event_attempts(meta, "near", trials)
    stats = qualification_metrics(batch, meta)
    assert batch.mean_normalized_score == 650.0 and not stats["passes_mean"]
    assert stats["silver_attempts"] == 4 and stats["passes_repeated"]
    trials[0].raw_score = meta.gold_threshold + miss
    batch = aggregate_event_attempts(meta, "near", trials)
    stats = qualification_metrics(batch, meta)
    assert batch.normalized_score == 850.0 and not stats["passes_gold"]
    assert not stats["gold_attempts"] and stats["passes_mean"]


def test_invalid_short_or_repeated_seed_list_cannot_qualify():
    meta = get_event_class("long_jump").META
    trials = _attempts(meta, [meta.gold_threshold] * 5)
    assert passes_event(aggregate_event_attempts(meta, "all", trials))
    for invalid in (trials[:1], trials[:4], trials + trials[:1], [trials[0]] * 5):
        stats = qualification_metrics(aggregate_event_attempts(meta, "sample", invalid), meta)
        assert not any(v for k, v in stats.items() if k.startswith("pass"))
    for marks in [[None] * 5, [meta.bronze_threshold] * 5]:
        attempts = _attempts(meta, marks)
        stats = qualification_metrics(aggregate_event_attempts(meta, "sample", attempts), meta)
        assert not any(v for k, v in stats.items() if k.startswith("pass"))
