"""Every registered event must be exercised offline on the two CI schedules."""

from pathlib import Path

import yaml

from olympics.core.registry import discover_events

ROOT = Path(__file__).resolve().parents[2]


def test_ci_builds_each_sealed_task_once():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    events = jobs["sealed-task"]["strategy"]["matrix"]["event"]
    assert jobs["robustness"]["strategy"]["matrix"]["event"] == events
    assert sorted(events) == sorted(name.replace("_", "-") for name in discover_events())
    for name in events:
        assert (ROOT / f"harbor_tasks/olympics-{name}/environment/sealed.zip").is_file()
