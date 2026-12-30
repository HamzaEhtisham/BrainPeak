"""Parameter-hash stage orchestration with partial rerun support."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Mapping, Sequence
from typing import Any
import json

from src.core.schemas import DataSource, StageResult
from src.core.storage import WorkspaceStore, parameter_hash


@dataclass(slots=True)
class StageExecution:
    result: StageResult
    cache_hit: bool


class PipelineOrchestrator:
    """Run only selected local stages and cache each parameterized result."""

    def __init__(self, workspace_root: str, case_id: str, *, data_source: DataSource) -> None:
        self.store = WorkspaceStore(workspace_root, case_id)
        self.data_source = data_source

    def run_stage(
        self,
        stage_name: str,
        parameters: Mapping[str, Any],
        operation: Callable[[], StageResult],
    ) -> StageExecution:
        cache_parameters = {"data_source": self.data_source, **dict(parameters)}
        cache_path = self.store.cache_path(stage_name, cache_parameters, suffix=".stage.json")
        if cache_path.is_file():
            result = StageResult.model_validate(json.loads(cache_path.read_text(encoding="utf-8")))
            return StageExecution(result=result, cache_hit=True)
        result = operation()
        if not isinstance(result, StageResult):
            raise TypeError("pipeline operations must return StageResult")
        result = result.model_copy(
            update={"parameter_hash": parameter_hash(cache_parameters), "data_source": self.data_source}
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.store.write_stage_result(result)
        return StageExecution(result=result, cache_hit=False)

    def run_selected(
        self,
        stages: Mapping[str, tuple[Mapping[str, Any], Callable[[], StageResult]]],
        *,
        selected: Sequence[str] | None = None,
    ) -> list[StageExecution]:
        names = list(selected) if selected is not None else list(stages)
        unknown = [name for name in names if name not in stages]
        if unknown:
            raise KeyError(f"unknown pipeline stages: {unknown}")
        return [
            self.run_stage(name, stages[name][0], stages[name][1])
            for name in names
        ]
