"""Typed request and result contracts for registered battery tools."""

from typing import Literal, Self

from pydantic import Field, NonNegativeInt, PositiveFloat, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.protocol import ProtocolFamily
from battery.domain.provenance import AnalysisProvenance, ArtifactRef
from battery.science.resistance import DCRSpec
from battery.science.segmentation import SegmentationSpec

DatasetOrigin = Literal["experimental", "simulated"]
DCRGroupKey = Literal["cell", "design", "batch", "cycle"]
DCRStatus = Literal["success", "partial", "not_applicable"]


def _require_unique(values: tuple[str, ...] | None, name: str) -> None:
    if values is not None and len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")


class NumericRange(DomainModel):
    """Inclusive, finite, ordered bounds. The containing field names the unit."""

    minimum: float
    maximum: float

    @model_validator(mode="after")
    def _validate_order(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self

    def contains(self, value: float) -> bool:
        return self.minimum <= value <= self.maximum


class CycleRange(DomainModel):
    """Inclusive, ordered, non-negative integer cycle bounds."""

    minimum: NonNegativeInt = Field(strict=True)
    maximum: NonNegativeInt = Field(strict=True)

    @model_validator(mode="after")
    def _validate_order(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self

    def contains(self, value: int) -> bool:
        return self.minimum <= value <= self.maximum


class DatasetSelection(DomainModel):
    """Catalog filters that pick candidate datasets, then filters evaluated inside them.

    Catalog IDs, protocol family, and origin select datasets without reading measurements.
    ``cycle_range`` and ``temperature_range_c`` are evaluated per pulse; a dataset without the
    channel needed by a requested filter is excluded with a diagnostic rather than silently kept.
    """

    cell_ids: tuple[NonBlankText, ...] | None = Field(default=None, min_length=1)
    design_ids: tuple[NonBlankText, ...] | None = Field(default=None, min_length=1)
    test_run_ids: tuple[NonBlankText, ...] | None = Field(default=None, min_length=1)
    protocol_family: ProtocolFamily | None = None
    cycle_range: CycleRange | None = None
    temperature_range_c: NumericRange | None = None
    origin: DatasetOrigin | None = None

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> Self:
        _require_unique(self.cell_ids, "cell_ids")
        _require_unique(self.design_ids, "design_ids")
        _require_unique(self.test_run_ids, "test_run_ids")
        return self


class DCRRequest(DomainModel):
    """Estimate DC resistance for every detected pulse in the selected datasets."""

    selection: DatasetSelection = DatasetSelection()
    method: DCRSpec = DCRSpec()
    segmentation: SegmentationSpec = SegmentationSpec()
    group_by: tuple[DCRGroupKey, ...] = ()
    include_diagnostics: bool = Field(
        default=True,
        description="Include per-pulse diagnostics. Dataset-level diagnostics are always kept.",
    )

    @model_validator(mode="after")
    def _validate_group_keys(self) -> Self:
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("group_by must not contain duplicate keys")
        times = self.method.measurement_times_s
        if len(set(times)) != len(times):
            raise ValueError("method.measurement_times_s must not repeat a time for summaries")
        return self


class DCRGroupValue(DomainModel):
    """One grouping key and its value: a catalog ID, or an integer cycle index."""

    key: DCRGroupKey
    value: NonBlankText | NonNegativeInt

    @model_validator(mode="after")
    def _validate_value_type(self) -> Self:
        if self.key == "cycle" and not isinstance(self.value, int):
            raise ValueError("a cycle group value must be an integer cycle index")
        if self.key != "cycle" and not isinstance(self.value, str):
            raise ValueError(f"a {self.key} group value must be a string ID")
        return self


class DCRSummary(DomainModel):
    """Aggregate for one group and measurement time.

    ``pulses_analyzed`` counts valid estimates, which alone enter the median. Unavailable and
    suspect attempts count in ``pulses_excluded``.
    """

    measurement_time_s: PositiveFloat
    group_values: tuple[DCRGroupValue, ...] = ()
    cells_analyzed: NonNegativeInt = Field(strict=True)
    pulses_analyzed: NonNegativeInt = Field(strict=True)
    pulses_excluded: NonNegativeInt = Field(strict=True)
    median_resistance_ohm: float | None = None
    median_area_specific_resistance_ohm_cm2: float | None = None

    @model_validator(mode="after")
    def _validate_counts(self) -> Self:
        if (self.median_resistance_ohm is None) != (self.pulses_analyzed == 0):
            raise ValueError("median_resistance_ohm is present exactly when pulses were analyzed")
        if self.cells_analyzed > self.pulses_analyzed:
            raise ValueError("cells_analyzed cannot exceed pulses_analyzed")
        return self


class DCRResult(DomainModel):
    """Summaries, run-level diagnostics, persisted detail, and provenance for one DCR call."""

    status: DCRStatus
    summaries: tuple[DCRSummary, ...] = ()
    diagnostics: tuple[AnalysisWarning, ...] = ()
    artifacts: tuple[ArtifactRef, ...] = ()
    provenance: AnalysisProvenance

    @model_validator(mode="after")
    def _validate_status(self) -> Self:
        analyzed = sum(summary.pulses_analyzed for summary in self.summaries)
        if (self.status == "not_applicable") != (analyzed == 0):
            raise ValueError("status is not_applicable exactly when no pulse was analyzed")
        if self.status == "not_applicable" and not self.diagnostics:
            raise ValueError("a not_applicable result must explain itself with diagnostics")
        return self
