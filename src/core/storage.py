"""Workspace persistence and deterministic cache helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .schemas import StageResult


def parameter_hash(parameters: Any) -> str:
    """Return a stable SHA-256 hash for JSON-compatible parameters."""

    try:
        canonical = json.dumps(parameters, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError) as exc:
        raise TypeError("parameters must be JSON serializable or have a stable string form") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a persisted artifact without loading it fully into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class WorkspaceStore:
    """Case-scoped storage rooted below the configured workspace directory."""

    def __init__(self, root: str | Path, case_id: str) -> None:
        if not case_id or case_id in {".", ".."} or Path(case_id).name != case_id:
            raise ValueError("case_id must be a non-empty single path component")
        self.root = Path(root)
        self.case_id = case_id
        self.case_root = self.root / case_id
        self.cache_root = self.case_root / "cache"
        self.case_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def artifact_path(self, relative_path: str | Path) -> Path:
        """Resolve an artifact path and reject traversal outside the case root."""

        candidate = (self.case_root / Path(relative_path)).resolve()
        case_root = self.case_root.resolve()
        if candidate != case_root and case_root not in candidate.parents:
            raise ValueError("artifact path escapes the case workspace")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    def write_json(self, relative_path: str | Path, payload: Any) -> Path:
        destination = self.artifact_path(relative_path)
        destination.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        return destination

    def read_json(self, relative_path: str | Path) -> Any:
        return json.loads(self.artifact_path(relative_path).read_text(encoding="utf-8"))

    def write_stage_result(self, result: StageResult) -> Path:
        return self.write_json(f"stages/{result.stage_name}/result.json", result.model_dump(mode="json"))

    def cache_path(self, stage_name: str, parameters: Any, suffix: str = ".json") -> Path:
        if not stage_name or Path(stage_name).name != stage_name:
            raise ValueError("stage_name must be a non-empty single path component")
        digest = parameter_hash(parameters)
        clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
        return self.cache_root / stage_name / f"{digest}{clean_suffix}"

    def has_cache(self, stage_name: str, parameters: Any, suffix: str = ".json") -> bool:
        return self.cache_path(stage_name, parameters, suffix).is_file()

    def write_cache_bytes(self, stage_name: str, parameters: Any, payload: bytes, suffix: str = ".bin") -> Path:
        destination = self.cache_path(stage_name, parameters, suffix)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        return destination

    def read_cache_bytes(self, stage_name: str, parameters: Any, suffix: str = ".bin") -> bytes:
        return self.cache_path(stage_name, parameters, suffix).read_bytes()
