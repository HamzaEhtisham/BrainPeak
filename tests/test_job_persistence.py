"""Atomic persistence tests for background job status files."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from unittest.mock import patch

app_module = importlib.import_module("src.api.app")


def test_job_status_replacement_never_exposes_partial_json(tmp_path: Path) -> None:
    case_root = tmp_path / "case"
    previous = {"job_id": "job-1", "status": "queued"}
    updated = {"job_id": "job-1", "status": "running", "progress": [1, 2, 3]}
    app_module._write_job(case_root, "job-1", previous)
    destination = case_root / "jobs" / "job-1.json"
    real_replace = os.replace
    observed: list[tuple[dict[str, object], dict[str, object]]] = []

    def verify_then_replace(source: str | Path, target: str | Path) -> None:
        observed.append(
            (
                json.loads(Path(target).read_text(encoding="utf-8")),
                json.loads(Path(source).read_text(encoding="utf-8")),
            )
        )
        real_replace(source, target)

    with patch.object(app_module.os, "replace", side_effect=verify_then_replace):
        app_module._write_job(case_root, "job-1", updated)

    assert observed == [(previous, updated)]
    assert json.loads(destination.read_text(encoding="utf-8")) == updated
    assert not list(destination.parent.glob("*.tmp"))
