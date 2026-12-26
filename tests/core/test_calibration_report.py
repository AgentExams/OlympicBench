"""Calibrations must describe the same sources and scores as the published table."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "change", ["table", "totals", "event_hash", "gate", "mean", "silver_count", "integrity"]
)
def test_rejects_stale_calibration(tmp_path, monkeypatch, change):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import verify_calibration

    monkeypatch.setattr(verify_calibration, "ROOT", tmp_path)
    for folder in ("src", "assets"):
        (tmp_path / folder).symlink_to(ROOT / folder, target_is_directory=True)
    manifest = json.loads((ROOT / "benchmark_manifest.json").read_text())
    table = (ROOT / "docs/SCORING.md").read_text()
    if change == "table":
        table = table.replace("triathlon", "stale_triathlon")
    if change == "totals":
        manifest["totals"]["passed_events"]["reference"] -= 1
    if change == "event_hash":
        manifest["events"]["triathlon"]["code_sha256"] = "0" * 64
    if change == "gate":
        manifest["qualification_revision"] = "stale"
    # Change a naive result without editing the displayed reference table.
    # The verifier must independently reconstruct counts from individual marks.
    naive = manifest["events"]["triathlon"]["naive"]
    if change == "mean":
        naive["mean_pts"] += 1
    if change == "silver_count":
        naive["silver_attempts"] += 1
    if change == "integrity":
        naive["attempts"][0]["integrity_errors"] = ["test-only inconsistency"]
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/SCORING.md").write_text(table)
    (tmp_path / "benchmark_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(AssertionError):
        verify_calibration.verify(False)
