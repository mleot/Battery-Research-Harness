"""Domain records for persisted artifacts, analysis provenance, and run lifecycles."""

import json
from datetime import UTC
from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.dataset import DatasetRef
from battery.domain.diagnostics import AnalysisWarning

SHA256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
RunStatus = Literal["running", "completed", "failed"]


def canonical_config_sha256(payload: dict[str, JsonValue]) -> str:
    """Compute the canonical SHA-256 digest of a JSON-compatible config mapping."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def serialize_resolved_config(config: DomainModel) -> tuple[dict[str, JsonValue], str]:
    """Return JSON-compatible settings and a canonical SHA-256 digest for a config model."""
    payload: dict[str, JsonValue] = config.model_dump(mode="json")
    return payload, canonical_config_sha256(payload)


class ArtifactRef(DomainModel):
    """Immutable reference to a persisted artifact or multi-file manifest."""

    artifact_id: NonBlankText
    media_type: NonBlankText
    uri: NonBlankText
    content_sha256: SHA256Hex
    schema_version: NonBlankText | None = None


class Citation(DomainModel):
    """A source snapshot outside the resolved scientific configuration."""

    paper_id: NonBlankText
    title: NonBlankText
    url: str = Field(pattern=r"^https://(doi\.org/10\.|arxiv\.org/abs/)\S+$")
    methods: tuple[NonBlankText, ...] = Field(min_length=1)


class AnalysisProvenance(DomainModel):
    """Immutable record of what inputs, resolved settings, code, and environment ran."""

    citations: tuple[Citation, ...] = ()
    analysis_id: NonBlankText
    tool_name: NonBlankText | None = None
    tool_version: NonBlankText | None = None
    method_name: NonBlankText
    method_version: NonBlankText
    code_revision: NonBlankText
    input_datasets: tuple[DatasetRef, ...] = ()
    input_artifacts: tuple[ArtifactRef, ...] = ()
    resolved_config: dict[str, JsonValue]
    resolved_config_sha256: SHA256Hex
    resolved_config_artifact: ArtifactRef | None = None
    environment_sha256: SHA256Hex
    executed_at: AwareDatetime
    random_seed: int | None = Field(default=None, strict=True)

    @model_validator(mode="after")
    def _validate_provenance(self) -> Self:
        if (self.tool_name is None) != (self.tool_version is None):
            raise ValueError("tool_name and tool_version must be specified together")
        expected_digest = canonical_config_sha256(self.resolved_config)
        if self.resolved_config_sha256 != expected_digest:
            raise ValueError("resolved_config_sha256 does not match resolved_config")
        return self


class AnalysisRun(DomainModel):
    """Execution lifecycle for long-running or multi-artifact analyses."""

    analysis_id: NonBlankText
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    status: RunStatus
    provenance: AnalysisProvenance | None = None
    result_artifacts: tuple[ArtifactRef, ...] = ()
    diagnostics: tuple[AnalysisWarning, ...] = ()

    @model_validator(mode="after")
    def _validate_run_state(self) -> Self:
        if self.status == "running" and self.finished_at is not None:
            raise ValueError("a running analysis cannot have finished_at")
        if self.finished_at is not None and self.finished_at.astimezone(
            UTC
        ) < self.started_at.astimezone(UTC):
            raise ValueError("finished_at must be at or after started_at")
        if self.provenance is not None and self.provenance.analysis_id != self.analysis_id:
            raise ValueError("provenance.analysis_id must match analysis_id")
        return self
