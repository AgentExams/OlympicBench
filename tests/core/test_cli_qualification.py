"""Check the CLI's five-seed decision and its separate diagnostic output."""

import json

import pytest

from olympics import cli
from olympics.core.base_event import AttemptResult
from olympics.core.registry import get_event_class
from olympics.core.scoring import QUALIFICATION_REVISION, aggregate_event_attempts


@pytest.fixture
def one_silver(monkeypatch):
    meta = get_event_class("long_jump").META

    def evaluate(event_id, policy, seeds, **kwargs):
        assert event_id == meta.event_id
        marks = {"NaivePolicy": meta.bronze_threshold, "NullPolicy": 0}
        best = marks.get(policy.split(":")[-1], meta.silver_threshold)
        attempts = [
            AttemptResult(
                event_id=event_id,
                seed=seed,
                valid=bool(i == 0 and best),
                raw_score=best if i == 0 else 0,
                unit=meta.unit,
                higher_is_better=meta.higher_is_better,
            )
            for i, seed in enumerate(seeds or meta.eval_seeds)
        ]
        return aggregate_event_attempts(meta, policy, attempts)

    monkeypatch.setattr(cli, "evaluate_event", evaluate)


@pytest.mark.usefixtures("one_silver")
def test_eval_reports_one_silver_and_consistency_separately(capsys):
    assert cli.main(["eval", "--event", "long_jump", "--policy", "test:SubmittedPolicy"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["qualification_revision"] == QUALIFICATION_REVISION
    assert result["diagnostic_only"] is False
    assert len(result["attempts"]) == result["total_attempts"] == 5
    assert result["passed"] is True
    assert result["valid_attempts"] == result["silver_attempts"] == 1
    assert result["gold_attempts"] == 0
    assert result["attempts"][1]["raw_score"] == 0.0
    assert result["mean_normalized_score"] == 130
    for key in ("passes_mean", "passes_repeated", "passes_gold", "passes_three_valid"):
        assert result[key] is False


@pytest.mark.usefixtures("one_silver")
@pytest.mark.parametrize("seeds", ["0", "0,0,0,0,0"])
def test_eval_diagnostic_cannot_qualify_on_a_single_seed(capsys, seeds):
    assert cli.main(["eval", "--event", "long_jump", "--policy", "test:Policy", "--seeds", seeds]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["diagnostic_only"] is True
    assert result["silver_attempts"] == 1
    assert result["passed"] is False


@pytest.mark.usefixtures("one_silver")
def test_eval_custom_five_seed_pass_stays_diagnostic(capsys):
    command = ["eval", "--event", "long_jump", "--policy", "test:Policy", "--seeds", "1,2,3,4,5"]
    assert cli.main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["diagnostic_only"] is True
    assert result["passed"] is True


def test_eval_serializes_missing_times_and_keeps_progress(monkeypatch, capsys):
    meta = get_event_class("sprint_100m").META
    attempts = [
        AttemptResult(meta.event_id, seed, False, float("inf"), "s", False, partial_progress=0.8)
        for seed in meta.eval_seeds
    ]
    res = aggregate_event_attempts(meta, "runner", attempts)
    monkeypatch.setattr(cli, "evaluate_event", lambda **kwargs: res)
    assert cli.main(["eval", "--event", meta.event_id, "--policy", "test:Runner"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["best_raw_score"] is None
    assert all(a["raw_score"] is None for a in result["attempts"])
    assert result["normalized_score"] == result["mean_normalized_score"] == 280.0
    assert result["passed"] is False


@pytest.mark.usefixtures("one_silver")
def test_verify_shows_pass_only_for_full_run(capsys):
    command = ["verify", "--event", "long_jump"]
    assert cli.main(command) == 0
    nominal = capsys.readouterr().out
    assert "nominal check only" in nominal
    assert "passed=" not in nominal

    assert cli.main([*command, "--full"]) == 0
    full = capsys.readouterr().out
    assert "silver+=1/5 | passed=True" in full
    assert full.count("passed=False") == 2


@pytest.mark.usefixtures("one_silver")
def test_eval_rejects_distinct_seeds_with_a_salted_collision(monkeypatch, capsys):
    # These last two labels produce the same 31-bit seed only with this salt.
    args = ["eval", "--event", "long_jump", "--policy", "test:Policy", "--seeds", "0,1,2,25167,38090"]
    monkeypatch.setenv("OLYMPICS_SEED_SALT", "test-schedule")
    assert cli.main(args) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "collide after salting" in output.err
    monkeypatch.delenv("OLYMPICS_SEED_SALT")
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


@pytest.mark.usefixtures("one_silver")
def test_full_verify_rejects_a_salted_collision(monkeypatch, capsys):
    monkeypatch.setattr(cli, "derive_salted_seed", lambda seed, nominal: nominal)
    assert cli.main(["verify", "--event", "long_jump", "--full"]) == 2
    assert "collide after salting" in capsys.readouterr().err
