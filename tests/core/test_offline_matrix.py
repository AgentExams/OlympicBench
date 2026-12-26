"""Every registered event must be exercised offline on the two CI schedules."""

import json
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


def test_ci_and_harbor_use_calibrated_physics_versions():
    runtime = json.loads((ROOT / "benchmark_manifest.json").read_text())["runtime"]
    pins = {f"{pkg}=={runtime[pkg]}" for pkg in ("mujoco", "numpy")}
    constraints = ROOT / "constraints-calibration.txt"
    assert pins <= set(constraints.read_text().splitlines())

    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    for name in ("python", "robustness"):
        commands = [step.get("run", "") for step in jobs[name]["steps"]]
        installs = [
            line.strip()
            for cmd in commands
            for line in cmd.splitlines()
            if line.strip().startswith("uv pip install ")
        ]
        assert installs and all(f"-c {constraints.name}" in line for line in installs), name
    for event in jobs["sealed-task"]["strategy"]["matrix"]["event"]:
        dockerfile = ROOT / f"harbor_tasks/olympics-{event}/environment/Dockerfile"
        assert pins <= set(dockerfile.read_text().split()), event
