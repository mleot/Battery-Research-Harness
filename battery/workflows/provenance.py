"""Execution lineage and status records for validated scientific workflows."""

from datetime import UTC
from typing import Literal, Self

from pydantic import AwareDatetime, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.provenance import ArtifactRef, SHA256Hex

WorkflowNodeStatus = Literal["completed", "not_applicable", "failed", "skipped"]
WorkflowRunStatus = Literal["completed", "partial", "failed"]


class WorkflowNodeRun(DomainModel):
    """Per-node execution outcome, provenance link, and serialized result reference."""

    node_id: NonBlankText
    tool_name: NonBlankText
    tool_version: NonBlankText
    status: WorkflowNodeStatus
    analysis_id: NonBlankText | None = None
    result_artifact: ArtifactRef | None = None
    outputs: tuple[ArtifactRef, ...] = ()
    diagnostics: tuple[AnalysisWarning, ...] = ()


class WorkflowRun(DomainModel):
    """End-to-end execution lineage for one workflow run."""

    workflow_run_id: NonBlankText
    workflow_id: NonBlankText
    spec: ArtifactRef | None = None
    spec_sha256: SHA256Hex
    node_runs: tuple[WorkflowNodeRun, ...]
    status: WorkflowRunStatus
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()

    @model_validator(mode="after")
    def _validate_run_state(self) -> Self:
        if self.finished_at is not None and self.finished_at.astimezone(
            UTC
        ) < self.started_at.astimezone(UTC):
            raise ValueError("finished_at must be at or after started_at")
        node_ids = [node.node_id for node in self.node_runs]
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("node_runs must have unique node_id values")
        return self
