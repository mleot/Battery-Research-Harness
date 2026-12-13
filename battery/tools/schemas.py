"""Typed request, selection, summary, and result contracts for analysis tools."""

from typing import Annotated, Literal, Self

from pydantic import Field, PositiveFloat, model_validator

from battery.domain.base import DomainModel, NonBlankText, Revision
from battery.domain.dataset import DatasetKey, DatasetOrigin, DatasetRef, RemoteDatasetRef
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.protocol import ProtocolFamily
from battery.domain.provenance import AnalysisProvenance, ArtifactRef
from battery.domain.segment import DataSegment
from battery.science.capacity import CapacitySpec, CycleCapacity
from battery.science.resistance import DCRSpec
from battery.science.segmentation import SegmentationSpec

AnalysisGroupKey = Literal["cell", "design", "batch", "cycle"]
AnalysisResultStatus = Literal["success", "partial", "not_applicable"]

# Backwards-compatible aliases for DCR-specific imports
DCRGroupKey = AnalysisGroupKey
DCRResultStatus = AnalysisResultStatus


class NumericRange(DomainModel):
    """Finite ordered numeric bounds; containing field defines units and valid domain."""

    minimum: float
    maximum: float

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class CycleRange(DomainModel):
    """Strict non-negative ordered integer bounds for cycle selection."""

    minimum: int = Field(ge=0, strict=True)
    maximum: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class DatasetSelection(DomainModel):
    """Catalog and within-trace filters selecting candidate datasets for analysis."""

    cell_ids: tuple[NonBlankText, ...] | None = Field(default=None, min_length=1)
    design_ids: tuple[NonBlankText, ...] | None = Field(default=None, min_length=1)
    test_run_ids: tuple[NonBlankText, ...] | None = Field(default=None, min_length=1)
    protocol_family: ProtocolFamily | None = None
    cycle_range: CycleRange | None = None
    temperature_range_c: NumericRange | None = None
    origin: DatasetOrigin | None = None


class GroupValue(DomainModel):
    """One discrete grouping key and its typed value."""

    key: AnalysisGroupKey
    value: NonBlankText | Annotated[int, Field(strict=True)]

    @model_validator(mode="after")
    def _validate_value_type(self) -> Self:
        if self.key == "cycle":
            if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0:
                raise ValueError("cycle group value must be a non-negative integer")
        elif not isinstance(self.value, str):
            raise ValueError(f"{self.key} group value must be a non-blank string")
        return self


DCRGroupValue = GroupValue


class ToolRequest(DomainModel):
    """Base contract for all typed tool requests."""


class ToolResult(DomainModel):
    """Base contract for all typed tool results."""


class DatasetSelectionRequest(ToolRequest):
    """Base request for tools that operate on a filtered set of cataloged datasets."""

    selection: DatasetSelection = Field(default_factory=DatasetSelection)


class AnalysisRequest(DatasetSelectionRequest):
    """Base request for grouped scientific analyses over selected datasets."""

    group_by: tuple[AnalysisGroupKey, ...] = ()
    include_diagnostics: bool = True

    @model_validator(mode="after")
    def _validate_unique_group_keys(self) -> Self:
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("group_by keys must be unique")
        return self


class AnalysisToolResult(ToolResult):
    """Base result for scientific analyses carrying status, diagnostics, artifacts, and provenance."""

    status: AnalysisResultStatus
    diagnostics: tuple[AnalysisWarning, ...] = ()
    artifacts: tuple[ArtifactRef, ...] = ()
    provenance: AnalysisProvenance


class DCRRequest(AnalysisRequest):
    """Typed request contract for DC resistance analysis across selected datasets."""

    method: DCRSpec = Field(default_factory=DCRSpec)
    segmentation: SegmentationSpec = Field(default_factory=SegmentationSpec)


class DCRSummary(DomainModel):
    """Aggregated DC resistance summary for one group and measurement time."""

    measurement_time_s: PositiveFloat
    group_values: tuple[GroupValue, ...] = ()
    cells_analyzed: int = Field(ge=0, strict=True)
    pulses_analyzed: int = Field(ge=0, strict=True)
    pulses_excluded: int = Field(ge=0, strict=True)
    median_resistance_ohm: float | None = None


class DCRResult(AnalysisToolResult):
    """Typed response from DC resistance analysis including diagnostics and provenance."""

    summaries: tuple[DCRSummary, ...] = ()


CapacityLens = Literal["aging", "rate_capability"]


class CapacityRequest(DatasetSelectionRequest):
    """Select per-cycle aging observations or per-discharge rate observations."""

    lens: CapacityLens
    dataset: DatasetKey | None = None
    method: CapacitySpec = Field(default_factory=CapacitySpec)
    nominal_capacity_ah: PositiveFloat | None = None

    @model_validator(mode="after")
    def _validate_lens(self) -> Self:
        if self.selection.protocol_family not in (None, self.lens):
            raise ValueError("selection.protocol_family must match the capacity lens")
        if self.lens == "aging" and self.nominal_capacity_ah is not None:
            raise ValueError("nominal_capacity_ah applies only to the rate_capability lens")
        return self


class CycleCapacityRecord(DomainModel):
    """A capacity observation and its exact source cycle interval."""

    segment: DataSegment
    metrics: CycleCapacity
    usable: bool


class CapacityResult(AnalysisToolResult):
    """Per-cycle capacity records and the lens used to judge applicability."""

    lens: CapacityLens
    cycles: tuple[CycleCapacityRecord, ...] = ()


class DatasetCatalogRequest(DatasetSelectionRequest):
    """Typed request contract for discovering matching datasets in the repository."""


class DatasetCatalogEntry(DomainModel):
    """Summary of one cataloged dataset with its resolved cell, design, and protocol context."""

    dataset: DatasetRef
    cell_id: NonBlankText | None = None
    design_id: NonBlankText | None = None
    batch_id: NonBlankText | None = None
    protocol_family: ProtocolFamily | None = None


class RemoteDatasetCatalogEntry(DomainModel):
    """Discovery metadata for an operator-configured source."""

    dataset: RemoteDatasetRef
    status: Literal["remote", "cached"]


class PrepareDatasetRequest(ToolRequest):
    """Prepare the exact dataset identity in the configured catalog."""

    dataset_id: NonBlankText
    revision: Revision


class PrepareDatasetResult(ToolResult):
    """A verified dataset reference or a structured explanation of failure."""

    status: Literal["ready", "not_found", "unavailable"]
    dataset: DatasetRef | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()


class DatasetCatalogResult(ToolResult):
    """Typed response listing cataloged datasets matching a selection."""

    datasets: tuple[DatasetCatalogEntry | RemoteDatasetCatalogEntry, ...] = ()
    total_count: int = Field(ge=0, strict=True)
