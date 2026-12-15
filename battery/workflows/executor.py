"""Deterministic execution of compiled scientific workflows."""

import copy
import json
from datetime import UTC, datetime
from hashlib import sha256
from typing import Protocol
from uuid import uuid4

from pydantic import JsonValue

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.provenance import ArtifactRef
from battery.tools.registry import ToolRegistry
from battery.tools.schemas import AnalysisToolResult
from battery.workflows.graph import CompiledNode, ValidatedWorkflow
from battery.workflows.provenance import (
    WorkflowNodeRun,
    WorkflowNodeStatus,
    WorkflowRun,
    WorkflowRunStatus,
)

_MISSING = object()


class WorkflowArtifactSink(Protocol):
    """Structural interface for persisting workflow specifications and node result artifacts."""

    def write_bytes(
        self,
        *,
        artifact_id: str,
        media_type: str,
        data: bytes,
        schema_version: str | None = None,
    ) -> ArtifactRef: ...


class WorkflowExecutionResult(DomainModel):
    """Completed workflow lineage paired with JSON-serialized outputs keyed by node_id."""

    run: WorkflowRun
    node_outputs: dict[str, dict[str, JsonValue]]


def _canonical_json_bytes(payload: dict[str, JsonValue]) -> bytes:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return encoded.encode("utf-8")


def _extract_path_value(payload: dict[str, JsonValue], field_path: str) -> object:
    current: object = payload
    for segment in field_path.split("."):
        if isinstance(current, list):
            if not segment.isdigit():
                return _MISSING
            index = int(segment)
            if index < 0 or index >= len(current):
                return _MISSING
            current = current[index]
        elif isinstance(current, dict):
            if segment not in current:
                return _MISSING
            current = current[segment]
        else:
            return _MISSING
    return current


def _assign_path_value(
    arguments: dict[str, JsonValue], target_field: str, value: JsonValue
) -> None:
    segments = target_field.split(".")
    cursor: dict[str, JsonValue] = arguments
    for segment in segments[:-1]:
        existing = cursor.get(segment)
        if existing is None:
            nested: dict[str, JsonValue] = {}
            cursor[segment] = nested
            cursor = nested
        elif isinstance(existing, dict):
            cursor = existing
        else:
            raise ValueError(
                f"cannot assign nested binding {target_field!r} through non-mapping {segment!r}"
            )
    cursor[segments[-1]] = value


def _resolve_node_arguments(
    node: CompiledNode, node_outputs: dict[str, dict[str, JsonValue]]
) -> tuple[dict[str, JsonValue] | None, AnalysisWarning | None]:
    resolved = copy.deepcopy(node.arguments)
    for binding in node.bindings:
        source_payload = node_outputs.get(binding.source.node_id)
        if source_payload is None:
            return None, AnalysisWarning(
                code="missing_binding_value",
                severity="warning",
                message=(
                    f"Skipped node {node.node_id!r}: upstream output for "
                    f"{binding.source.node_id!r} is unavailable."
                ),
                affected_ids=(node.node_id, binding.source.node_id),
            )
        value = _extract_path_value(source_payload, binding.source.field_path)
        if value is _MISSING:
            return None, AnalysisWarning(
                code="missing_binding_value",
                severity="warning",
                message=(
                    f"Skipped node {node.node_id!r}: bound output "
                    f"{binding.source.node_id}.{binding.source.field_path} produced no value."
                ),
                affected_ids=(node.node_id, binding.source.node_id),
            )
        _assign_path_value(resolved, binding.target_field, value)  # type: ignore[arg-type]
    return resolved, None


def _compute_run_status(node_runs: list[WorkflowNodeRun]) -> WorkflowRunStatus:
    completed_count = sum(1 for run in node_runs if run.status == "completed")
    failed_count = sum(1 for run in node_runs if run.status == "failed")
    if completed_count == len(node_runs):
        return "completed"
    if failed_count > 0 and completed_count == 0:
        return "failed"
    return "partial"


def execute_workflow(
    workflow: ValidatedWorkflow,
    *,
    registry: ToolRegistry,
    artifact_store: WorkflowArtifactSink | None = None,
    workflow_run_id: str | None = None,
) -> WorkflowExecutionResult:
    """Execute a compiled workflow in topological order and record full provenance."""
    if workflow_run_id is not None and not workflow_run_id.strip():
        raise ValueError("workflow_run_id must be non-blank")

    started_at = datetime.now(UTC)
    run_id = workflow_run_id or f"wf-run-{uuid4().hex[:12]}"

    spec_payload: dict[str, JsonValue] = workflow.spec.model_dump(mode="json")
    spec_bytes = _canonical_json_bytes(spec_payload)
    spec_sha256 = sha256(spec_bytes).hexdigest()
    spec_artifact = (
        artifact_store.write_bytes(
            artifact_id=f"{run_id}-spec",
            media_type="application/json",
            data=spec_bytes,
            schema_version="workflow_spec.v1",
        )
        if artifact_store is not None
        else None
    )

    node_by_id = {node.node_id: node for node in workflow.nodes}
    node_statuses: dict[str, WorkflowNodeStatus] = {}
    node_outputs: dict[str, dict[str, JsonValue]] = {}
    node_runs: list[WorkflowNodeRun] = []
    run_diagnostics: list[AnalysisWarning] = []

    for node_id in workflow.execution_order:
        node = node_by_id[node_id]

        blocked_deps = tuple(
            dep_id
            for dep_id in node.depends_on
            if node_statuses.get(dep_id) in ("failed", "skipped")
        )
        if blocked_deps:
            diagnostic = AnalysisWarning(
                code="upstream_node_unavailable",
                severity="warning",
                message=(
                    f"Skipped node {node_id!r} because upstream node(s) "
                    f"{', '.join(blocked_deps)} did not complete."
                ),
                affected_ids=(node_id, *blocked_deps),
            )
            node_statuses[node_id] = "skipped"
            run_diagnostics.append(diagnostic)
            node_runs.append(
                WorkflowNodeRun(
                    node_id=node_id,
                    tool_name=node.tool_name,
                    tool_version=node.tool_version,
                    status="skipped",
                    diagnostics=(diagnostic,),
                )
            )
            continue

        resolved_args, skip_diagnostic = _resolve_node_arguments(node, node_outputs)
        if skip_diagnostic is not None or resolved_args is None:
            assert skip_diagnostic is not None
            node_statuses[node_id] = "skipped"
            run_diagnostics.append(skip_diagnostic)
            node_runs.append(
                WorkflowNodeRun(
                    node_id=node_id,
                    tool_name=node.tool_name,
                    tool_version=node.tool_version,
                    status="skipped",
                    diagnostics=(skip_diagnostic,),
                )
            )
            continue

        try:
            tool = registry.get(node.tool_name, node.tool_version)
            request = tool.request_type.model_validate(resolved_args)
            result = tool.handler(request)
            if not isinstance(result, tool.result_type):
                raise TypeError(
                    f"tool {node.tool_name}@{node.tool_version} returned {type(result).__name__}, "
                    f"expected {tool.result_type.__name__}"
                )
        except Exception as error:
            diagnostic = AnalysisWarning(
                code="node_execution_failed",
                severity="error",
                message=f"Node {node_id!r} ({node.tool_name}@{node.tool_version}) failed: {error}",
                affected_ids=(node_id,),
            )
            node_statuses[node_id] = "failed"
            run_diagnostics.append(diagnostic)
            node_runs.append(
                WorkflowNodeRun(
                    node_id=node_id,
                    tool_name=node.tool_name,
                    tool_version=node.tool_version,
                    status="failed",
                    diagnostics=(diagnostic,),
                )
            )
            continue

        result_payload: dict[str, JsonValue] = result.model_dump(mode="json")
        node_outputs[node_id] = result_payload
        result_artifact = (
            artifact_store.write_bytes(
                artifact_id=f"{run_id}-{node_id}-result",
                media_type="application/json",
                data=_canonical_json_bytes(result_payload),
                schema_version=f"{node.tool_name}.result.v{node.tool_version}",
            )
            if artifact_store is not None
            else None
        )

        if isinstance(result, AnalysisToolResult):
            analysis_id = result.provenance.analysis_id
            outputs = result.artifacts
            node_diagnostics = result.diagnostics
            node_status: WorkflowNodeStatus = (
                "not_applicable" if result.status == "not_applicable" else "completed"
            )
        else:
            analysis_id = None
            outputs = ()
            node_diagnostics = ()
            node_status = "completed"

        node_statuses[node_id] = node_status
        node_runs.append(
            WorkflowNodeRun(
                node_id=node_id,
                tool_name=node.tool_name,
                tool_version=node.tool_version,
                status=node_status,
                analysis_id=analysis_id,
                result_artifact=result_artifact,
                outputs=outputs,
                diagnostics=node_diagnostics,
            )
        )

    finished_at = max(datetime.now(UTC), started_at)
    workflow_run = WorkflowRun(
        workflow_run_id=run_id,
        workflow_id=workflow.spec.workflow_id,
        spec=spec_artifact,
        spec_sha256=spec_sha256,
        node_runs=tuple(node_runs),
        status=_compute_run_status(node_runs),
        started_at=started_at,
        finished_at=finished_at,
        diagnostics=tuple(run_diagnostics),
    )
    return WorkflowExecutionResult(run=workflow_run, node_outputs=node_outputs)
