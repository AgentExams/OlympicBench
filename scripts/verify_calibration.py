"""Check source fingerprints and optionally every regenerated reference replay."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from olympics import __version__
from olympics.core.base_event import AttemptResult
from olympics.core.registry import discover_events
from olympics.core.scoring import (
    QUALIFICATION_REVISION,
    aggregate_event_attempts,
    attempt_points,
    qualification_metrics,
)
from olympics.replay.format import read_olyr

if __package__:
    from .build_report import (
        DECATHLON_IDS,
        PASS_COMPARISONS,
        TIERS,
        render_scoring_markdown,
        sha256_tree,
    )
else:
    from build_report import (
        DECATHLON_IDS,
        PASS_COMPARISONS,
        TIERS,
        render_scoring_markdown,
        sha256_tree,
    )

ROOT = Path(__file__).resolve().parents[1]


def verify(with_replays: bool) -> None:
    if not __debug__:
        raise RuntimeError("Calibration checks require Python assertions")
    manifest = json.loads((ROOT / "benchmark_manifest.json").read_text())
    source = ROOT / "src/olympics"
    assert manifest["version"] == __version__
    assert manifest["qualification_revision"] == QUALIFICATION_REVISION
    assert manifest["assets_sha256"] == sha256_tree(ROOT / "assets/menagerie/unitree_g1")
    hashes = {key: sha256_tree(source / key) for key in ("core", "sdk")}
    for key, digest in hashes.items():
        assert manifest[f"{key}_sha256"] == digest, key
    events = discover_events()
    assert set(events) == set(manifest["events"])
    rows = list(manifest["events"].values())
    assert manifest["event_count"] == len(rows)
    totals = manifest["totals"]
    for tier in TIERS:
        points = {eid: row[tier]["pts"] for eid, row in manifest["events"].items()}
        passed = [row[tier]["pts"] for row in rows if row[tier]["passed"]]
        assert totals["all"][tier] == round(sum(points.values()), 2)
        assert totals["decathlon"][tier] == round(sum(points[e] for e in DECATHLON_IDS), 2)
        assert totals["passed_points"][tier] == round(sum(passed), 2)
        assert totals["passed_events"][tier] == len(passed)
        for key in PASS_COMPARISONS:
            assert totals["qualification_counts"][key][tier] == sum(row[tier][key] for row in rows)
    expected = render_scoring_markdown(
        rows, totals, datetime.fromisoformat(manifest["generated_at_utc"])
    )
    assert (ROOT / "docs/SCORING.md").read_text() == expected, "Stale docs/SCORING.md"
    count = 0
    for eid, cls in events.items():
        row = manifest["events"][eid]
        assert row["event_id"] == eid
        hashes["event"] = sha256_tree(source / "events" / eid)
        assert hashes["event"] == row["code_sha256"], eid
        assert row["eval_seeds"] == list(cls.META.eval_seeds), eid
        for tier in TIERS:
            scores = row[tier]
            tries = scores["attempts"]
            assert [a["seed"] for a in tries] == row["eval_seeds"], (eid, tier)
            attempts = []
            for a in tries:
                assert a["integrity_ok"] == (not a["integrity_errors"]), (eid, tier, a["seed"])
                assert a["valid"] == (a["raw"] is not None), (eid, tier, a["seed"])
                attempt = AttemptResult(
                    event_id=eid,
                    seed=a["seed"],
                    valid=a["valid"],
                    raw_score=a["raw"] if a["valid"] else 0.0,
                    unit=cls.META.unit,
                    higher_is_better=cls.META.higher_is_better,
                    partial_progress=a["partial_progress"],
                    integrity_ok=a["integrity_ok"],
                    integrity_errors=a["integrity_errors"],
                )
                assert round(attempt_points(attempt, cls.META), 2) == a["pts"], (
                    eid,
                    tier,
                    a["seed"],
                )
                attempts.append(attempt)
            result = aggregate_event_attempts(cls.META, tier, attempts)
            assert scores["total"] == result.total_attempts, (eid, tier)
            assert scores["valid"] == result.valid_attempts, (eid, tier)
            assert scores["medal"] == result.medal, (eid, tier)
            assert scores["best"] == (result.best_raw_score if result.valid_attempts else 0.0), (
                eid,
                tier,
            )
            assert scores["pts"] == result.normalized_score, (eid, tier)
            assert scores["mean_pts"] == result.mean_normalized_score, (eid, tier)
            assert scores["std_pts"] == result.std_normalized_score, (eid, tier)
            for key, value in qualification_metrics(result, cls.META).items():
                assert scores[key] == value, (eid, tier, key)
        if not with_replays:
            continue
        for attempt in row["reference"]["attempts"]:
            path = ROOT / "artifacts/replays" / eid / f"reference__s{attempt['seed']}.olyr"
            header, frames = read_olyr(path)
            result = header["result"]
            assert header["source_sha256"] == hashes, path
            assert header["benchmark_version"] == manifest["version"], path
            assert header["scoring_revision"] == manifest["scoring_revision"], path
            assert header["event"]["id"] == eid and header["seed"] == attempt["seed"], path
            assert np.isfinite(frames).all() and len(frames) == header["timing"]["n_frames"], path
            assert result["valid"] == attempt["valid"], path
            assert result["integrity_ok"] == attempt["integrity_ok"], path
            assert result["normalized_score"] == attempt["pts"], path
            assert [f["code"] for f in result["fouls"]] == attempt["fouls"], path
            finish = [m for m in header["marks"] if m["kind"] == "finish"]
            if attempt["valid"]:
                assert result["raw_score"] == attempt["raw"], path
                if not cls.META.higher_is_better:
                    assert [m["value"] for m in finish] == [attempt["raw"]], path
                if eid == "javelin_throw":
                    marks = [m["value"] for m in header["marks"] if m["kind"] == "landing_mark"]
                    assert marks == [attempt["raw"]], path
            else:
                assert not finish, path
            count += 1
    print(f"Verified {len(events)} event calibrations and {count} reference replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", action="store_true")
    verify(parser.parse_args().replays)
