"""Bind a persisted five-attempt grade to the controller and simulator that produced it."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import uuid
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from olympics import __version__


def runtime_digest(event_id: str, package: Path | None = None) -> str:
    """Hash the installed runtime sources for one event, excluding policies and bytecode."""
    if not event_id.isidentifier():
        raise ValueError("Invalid event ID")
    root = package if package is not None else Path(__file__).resolve().parents[1]
    event = root / "events" / event_id
    if not (event / "event.py").is_file():
        raise ValueError("No runtime for this event")
    modules = [root / "__init__.py", root / "events" / "__init__.py"]
    for directory in (root / "core", root / "sdk", event):
        modules.extend(directory.glob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(modules):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fingerprints(event_id: str, policy: Path, grader: Path) -> dict[str, Any]:
    """Record only the presence of a private salt. Its value stays with the operator."""
    return {
        "schema": 1,
        "event_id": event_id,
        "policy_sha256": file_digest(policy),
        "grader_sha256": file_digest(grader),
        "runtime_sha256": runtime_digest(event_id),
        "salted": bool(os.environ.get("OLYMPICS_SEED_SALT")),
        "benchmark": __version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }


def grade_inputs(event_id: str, policy: Path, grader: Path) -> dict[str, Any]:
    """Identify a new execution, even when rerunning identical inputs."""
    return {"run_id": str(uuid.uuid4()), **_fingerprints(event_id, policy, grader)}


def outcome_digest(review: dict[str, Any]) -> str:
    """Fingerprint the JSON metrics and individual outcomes, independently of whitespace."""
    payload = {k: review[k] for k in ("metrics", "result")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def verify_receipt(review: dict[str, Any], event_id: str, policy: Path, grader: Path) -> None:
    """Validate a saved review against the files and runtime used for this invocation."""
    record = review.get("provenance")
    if not isinstance(record, dict):
        raise TypeError("Expected a provenance record")
    try:
        uuid.UUID(str(record.get("run_id")))
    except ValueError as exc:
        raise ValueError("Invalid run_id") from exc
    expected = _fingerprints(event_id, policy, grader)
    expected["outcome_sha256"] = outcome_digest(review)
    for key, value in expected.items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f"Receipt mismatch for {key}")
