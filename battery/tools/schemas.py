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

    minimum: float = Field(description="Inclusive lower numeric bound.")
    maximum: float = Field(description="Inclusive upper numeric bound.")

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class CycleRange(DomainModel):
    """Strict non-negative ordered integer bounds for cycle selection."""

    minimum: int = Field(ge=0, strict=True, description="Inclusive lower cycle index bound.")
    maximum: int = Field(ge=0, strict=True, description="Inclusive upper cycle index bound.")

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class DatasetSelection(DomainModel):
    """Catalog and within-trace filters selecting candidate datasets for analysis."""

    cell_ids: tuple[NonBlankText, ...] | None = Field(
        default=None,
        min_length=1,
        description="Restrict to datasets belonging to these specific cell IDs.",
    )
    design_ids: tuple[NonBlankText, ...] | None = Field(
        default=None,
        min_length=1,
        description="Restrict to datasets whose resolved cell belongs to these cell design IDs.",
    )
    test_run_ids: tuple[NonBlankText, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Restrict to datasets produced by these archived test run IDs "
            "(useful for experimental runs without cell_id)."
        ),
    )
    protocol_family: ProtocolFamily | None = Field(
        default=None,
        description=(
            "Restrict to datasets from one protocol family (for example 'hppc', 'dcir', "
            "'pulse', 'gitt', 'aging', 'rate_capability', or 'eis')."
        ),
    )
    cycle_range: CycleRange | None = Field(
        default=None,
        description="Optional inclusive cycle_index bounds applied after loading a cycling trace.",
    )
    temperature_range_c: NumericRange | None = Field(
        default=None,
        description=(
            "Optional inclusive mean ambient temperature bounds in degrees Celsius "
            "applied after loading a cycling trace."
        ),
    )
    origin: DatasetOrigin | None = Field(
        default=None,
        description="Restrict by data provenance: 'experimental' (measured) or 'simulated'.",
    )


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

    selection: DatasetSelection = Field(
        default_factory=DatasetSelection,
        description=(
            "Catalog and within-trace filters selecting which datasets to inspect or analyze. "
            "Omit or pass {} to match all cataloged datasets."
        ),
    )


class AnalysisRequest(DatasetSelectionRequest):
    """Base request for grouped scientific analyses over selected datasets."""

    group_by: tuple[AnalysisGroupKey, ...] = Field(
        default=(),
        description=(
            "Unique metadata keys to aggregate summaries by ('cell', 'design', 'batch', "
            "'cycle'). Omit or pass [] for a single overall summary."
        ),
    )
    include_diagnostics: bool = Field(
        default=True,
        description=(
            "When true, include informational and warning diagnostics alongside summaries; "
            "when false, return only error-severity diagnostics."
        ),
    )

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

    method: DCRSpec = Field(
        default_factory=DCRSpec,
        description=(
            "DC resistance calculation settings (measurement_times_s, baseline_window_s, "
            "interpolation, current step threshold, and optional area normalization)."
        ),
    )
    segmentation: SegmentationSpec = Field(
        default_factory=SegmentationSpec,
        description=(
            "Pulse detection settings (current_threshold_a and minimum_duration_s) used to "
            "identify rest baselines and active current pulses in each cycling trace."
        ),
    )


class DCRSummary(DomainModel):
    """Aggregated DC resistance summary for one group and measurement time."""

    measurement_time_s: PositiveFloat
    group_values: tuple[GroupValue, ...] = ()
    cells_analyzed: int = Field(ge=0, strict=True)
    pulses_analyzed: int = Field(ge=0, strict=True)
    pulses_excluded: int = Field(ge=0, strict=True)
    median_resistance_ohm: float | None = None
    median_area_specific_resistance_ohm_cm2: float | None = None


class DCRResult(AnalysisToolResult):
    """Typed response from DC resistance analysis including diagnostics and provenance."""

    summaries: tuple[DCRSummary, ...] = ()


CapacityLens = Literal["aging", "rate_capability"]


class CapacityRequest(DatasetSelectionRequest):
    """Select per-cycle aging observations or per-discharge rate observations."""

    lens: CapacityLens = Field(
        description=(
            "Capacity analysis lens: 'aging' (requires both charge and discharge phases) or "
            "'rate_capability' (evaluates per-discharge capacity and mean discharge current)."
        )
    )
    dataset: DatasetKey | None = Field(
        default=None,
        description=(
            "Optional exact dataset key (dataset_id and revision) to target; prepares a "
            "matching operator-configured remote dataset if not already cached locally."
        ),
    )
    method: CapacitySpec = Field(
        default_factory=CapacitySpec,
        description="Cycle capacity integration settings (maximum_gap_s and current_threshold_a).",
    )
    nominal_capacity_ah: PositiveFloat | None = Field(
        default=None,
        description=(
            "Optional nominal cell capacity in ampere-hours (Ah) for computing discharge C-rate "
            "under the rate_capability lens."
        ),
    )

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

    dataset_id: NonBlankText = Field(
        description="Exact dataset_id of the cataloged or configured remote dataset to prepare."
    )
    revision: Revision = Field(
        description="Exact immutable integer revision of the dataset to verify or prepare."
    )


class PrepareDatasetResult(ToolResult):
    """A verified dataset reference or a structured explanation of failure."""

    status: Literal["ready", "not_found", "unavailable"]
    dataset: DatasetRef | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()


class DatasetCatalogResult(ToolResult):
    """Typed response listing cataloged datasets matching a selection."""

    datasets: tuple[DatasetCatalogEntry | RemoteDatasetCatalogEntry, ...] = ()
    total_count: int = Field(ge=0, strict=True)
