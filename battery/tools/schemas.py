"""Typed request, selection, summary, and result contracts for analysis tools."""

from typing import Annotated, Literal, Self

from pydantic import Field, PositiveFloat, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.dataset import DatasetOrigin, DatasetRef
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.protocol import ProtocolFamily
from battery.domain.provenance import AnalysisProvenance, ArtifactRef
from battery.science.resistance import DCRSpec
from battery.science.segmentation import SegmentationSpec

AnalysisGroupKey = Literal["cell", "design", "batch", "cycle"]
AnalysisResultStatus = Literal["success", "partial", "not_applicable"]

# Backwards-compatible aliases for DCR-specific imports
DCRGroupKey = AnalysisGroupKey
DCRResultStatus = AnalysisResultStatus


class NumericRange(DomainModel):
    """Finite ordered numeric bounds; containing field defines units and valid domain."""

    minimum: float = Field(description="Inclusive lower bound (must not exceed maximum).")
    maximum: float = Field(description="Inclusive upper bound (must be >= minimum).")

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class CycleRange(DomainModel):
    """Strict non-negative ordered integer bounds for cycle selection."""

    minimum: int = Field(
        ge=0,
        strict=True,
        description="Inclusive starting cycle index (non-negative integer).",
    )
    maximum: int = Field(
        ge=0,
        strict=True,
        description="Inclusive ending cycle index (non-negative integer >= minimum).",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class CatalogSelection(DomainModel):
    """Catalog-level metadata filters evaluated without opening measurement files."""

    dataset_ids: tuple[NonBlankText, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Restrict to specific dataset IDs discovered from list_datasets "
            "(for example ['bda-fzj-hppc']). Omit to include all datasets."
        ),
    )
    cell_ids: tuple[NonBlankText, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Restrict to datasets belonging to these specimen cell IDs. "
            "Note: archival imports without specimen metadata have cell_id=null."
        ),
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
    origin: DatasetOrigin | None = Field(
        default=None,
        description="Restrict by data provenance: 'experimental' (measured) or 'simulated'.",
    )


class DatasetSelection(CatalogSelection):
    """Catalog and within-trace filters selecting candidate datasets and pulses for analysis."""

    cycle_range: CycleRange | None = Field(
        default=None,
        description=(
            "Optional inclusive cycle_index bounds applied to detected pulses after loading "
            "each cycling trace."
        ),
    )
    temperature_range_c: NumericRange | None = Field(
        default=None,
        description=(
            "Optional inclusive mean pulse ambient temperature bounds in degrees Celsius "
            "applied after loading each cycling trace."
        ),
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
            "Catalog and within-trace filters selecting which datasets and pulses to analyze. "
            "Omit to analyze all matching datasets in the repository."
        ),
    )


class AnalysisRequest(DatasetSelectionRequest):
    """Base request for grouped scientific analyses over selected datasets."""

    group_by: tuple[AnalysisGroupKey, ...] = Field(
        default=(),
        description=(
            "Unique metadata keys to aggregate summaries by ('cell', 'design', 'batch', "
            "'cycle'). Omit or pass [] for a single overall summary; avoid 'cell'/'design'/"
            "'batch' on archival datasets where cell_id is null."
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


class DCRResult(AnalysisToolResult):
    """Typed response from DC resistance analysis including diagnostics and provenance."""

    summaries: tuple[DCRSummary, ...] = ()


class DatasetCatalogRequest(ToolRequest):
    """Typed request contract for discovering matching datasets in the repository."""

    selection: CatalogSelection = Field(
        default_factory=CatalogSelection,
        description=(
            "Catalog metadata filters (dataset_ids, cell_ids, design_ids, test_run_ids, "
            "protocol_family, origin). Omit or pass {} to list all cataloged datasets."
        ),
    )


class DatasetCatalogEntry(DomainModel):
    """Summary of one cataloged dataset with its resolved cell, design, and protocol context."""

    dataset: DatasetRef
    cell_id: NonBlankText | None = None
    design_id: NonBlankText | None = None
    batch_id: NonBlankText | None = None
    protocol_family: ProtocolFamily | None = None


class DatasetCatalogResult(ToolResult):
    """Typed response listing cataloged datasets matching a selection."""

    datasets: tuple[DatasetCatalogEntry, ...] = ()
    total_count: int = Field(ge=0, strict=True)
