"""Reusable pulse and cycle segmentation over explicit cycling samples.

Detection functions accept a row-ordered ``pl.DataFrame`` and return zero-based, half-open row
intervals relative to that frame. They never read storage. ``pulse_segments_for_window`` turns a
detected window into storage bookmarks once the caller supplies the exact ``DatasetRef``.
"""

from math import isfinite
from typing import Literal, Self

import polars as pl
from pydantic import Field, PositiveFloat, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.dataset import DatasetRef
from battery.domain.segment import DataSegment

_TIME_COLUMN = "test_time_second"
_CURRENT_COLUMN = "current_ampere"
_CYCLE_COLUMN = "cycle_count"


class RowInterval(DomainModel):
    """A non-empty, zero-based half-open row interval in a sample frame."""

    start_row: int = Field(ge=0, strict=True)
    stop_row_exclusive: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def _validate_order(self) -> Self:
        if self.start_row >= self.stop_row_exclusive:
            raise ValueError("start_row must be less than stop_row_exclusive")
        return self


class SegmentationSpec(DomainModel):
    """Settings for detecting constant-current pulses between rest periods.

    A row is at rest when ``|current| < current_threshold_a``. A pulse is a maximal run of
    non-rest rows whose current stays within ``current_tolerance_a`` of the run's first sample.
    Pulse duration runs from onset to the first sample after the run (the next step boundary),
    or to the last sample when the data end during the pulse.
    """

    method_version: Literal["1.0"] = "1.0"
    current_threshold_a: PositiveFloat = Field(
        default=0.05, description="Absolute current below which a sample is treated as rest."
    )
    current_tolerance_a: PositiveFloat = Field(
        default=0.05, description="Allowed deviation from the onset current within one pulse."
    )
    minimum_duration_s: PositiveFloat = 1.0
    maximum_duration_s: PositiveFloat = Field(
        default=120.0,
        description="Longer constant-current steps are treated as cycling steps, not pulses.",
    )

    @model_validator(mode="after")
    def _validate_duration_bounds(self) -> Self:
        if self.minimum_duration_s >= self.maximum_duration_s:
            raise ValueError("minimum_duration_s must be less than maximum_duration_s")
        return self


class PulseWindow(DomainModel):
    """Row intervals for one detected pulse with its adjacent rest periods."""

    baseline: RowInterval | None = None
    pulse: RowInterval
    relaxation: RowInterval | None = None
    onset_time_s: float
    duration_s: PositiveFloat
    current_a: float

    @model_validator(mode="after")
    def _validate_adjacency(self) -> Self:
        if self.baseline is not None and self.baseline.stop_row_exclusive != self.pulse.start_row:
            raise ValueError("baseline must end where the pulse starts")
        if self.relaxation is not None and (
            self.relaxation.start_row != self.pulse.stop_row_exclusive
        ):
            raise ValueError("relaxation must start where the pulse ends")
        return self


class CycleWindow(DomainModel):
    """Contiguous rows that share one recorded cycle index."""

    cycle_index: int = Field(ge=0, strict=True)
    rows: RowInterval


class PulseSegments(DomainModel):
    """Ordered, non-overlapping segments for one pulse event in a single dataset revision."""

    baseline: DataSegment | None = None
    pulse: DataSegment
    relaxation: DataSegment | None = None

    @model_validator(mode="after")
    def _validate_segment_order(self) -> Self:
        if self.baseline is not None:
            if self.baseline.dataset != self.pulse.dataset:
                raise ValueError("baseline and pulse segments must share the same dataset revision")
            if self.baseline.stop_row_exclusive > self.pulse.start_row:
                raise ValueError("baseline segment must precede pulse segment without overlap")
        if self.relaxation is not None:
            if self.relaxation.dataset != self.pulse.dataset:
                raise ValueError(
                    "relaxation and pulse segments must share the same dataset revision"
                )
            if self.pulse.stop_row_exclusive > self.relaxation.start_row:
                raise ValueError("relaxation segment must follow pulse segment without overlap")
        return self


def _finite_column(samples: pl.DataFrame, name: str) -> list[float]:
    if name not in samples.columns:
        raise ValueError(f"samples are missing required column {name!r}")
    values = samples.get_column(name).to_list()
    if any(value is None or not isfinite(value) for value in values):
        raise ValueError(f"column {name!r} must contain only finite values")
    return values


def _current_runs(currents: list[float], spec: SegmentationSpec) -> list[tuple[int, int, bool]]:
    """Split rows into maximal (start, stop, is_rest) runs of rest or constant current."""
    runs: list[tuple[int, int, bool]] = []
    start = 0
    for index in range(1, len(currents) + 1):
        if index < len(currents):
            onset_current = currents[start]
            onset_is_rest = abs(onset_current) < spec.current_threshold_a
            is_rest = abs(currents[index]) < spec.current_threshold_a
            if is_rest == onset_is_rest and (
                is_rest or abs(currents[index] - onset_current) <= spec.current_tolerance_a
            ):
                continue
        runs.append((start, index, abs(currents[start]) < spec.current_threshold_a))
        start = index
    return runs


def detect_pulses(samples: pl.DataFrame, *, spec: SegmentationSpec) -> tuple[PulseWindow, ...]:
    """Detect constant-current pulses and their immediately adjacent rest periods.

    Only a rest run directly before (after) a pulse becomes its baseline (relaxation). Back-to-back
    pulses with no rest between them therefore have no baseline, which downstream methods report.
    Current sign is preserved; the canonical cycling convention is charging-positive.
    """
    if samples.is_empty():
        return ()
    times = _finite_column(samples, _TIME_COLUMN)
    currents = _finite_column(samples, _CURRENT_COLUMN)
    if any(right < left for left, right in zip(times, times[1:], strict=False)):
        raise ValueError(f"column {_TIME_COLUMN!r} must be non-decreasing")

    runs = _current_runs(currents, spec)
    windows: list[PulseWindow] = []
    for position, (start, stop, is_rest) in enumerate(runs):
        if is_rest:
            continue
        end_time_s = times[stop] if stop < len(times) else times[stop - 1]
        duration_s = end_time_s - times[start]
        if not spec.minimum_duration_s <= duration_s <= spec.maximum_duration_s:
            continue
        before = runs[position - 1] if position > 0 else None
        after = runs[position + 1] if position + 1 < len(runs) else None
        windows.append(
            PulseWindow(
                baseline=RowInterval(start_row=before[0], stop_row_exclusive=before[1])
                if before is not None and before[2]
                else None,
                pulse=RowInterval(start_row=start, stop_row_exclusive=stop),
                relaxation=RowInterval(start_row=after[0], stop_row_exclusive=after[1])
                if after is not None and after[2]
                else None,
                onset_time_s=times[start],
                duration_s=duration_s,
                current_a=currents[start],
            )
        )
    return tuple(windows)


def detect_cycles(samples: pl.DataFrame) -> tuple[CycleWindow, ...]:
    """Group contiguous rows by the recorded ``cycle_count`` channel in original row order."""
    if samples.is_empty():
        return ()
    if _CYCLE_COLUMN not in samples.columns:
        raise ValueError(f"samples are missing required column {_CYCLE_COLUMN!r}")
    cycles = samples.get_column(_CYCLE_COLUMN).to_list()
    if any(cycle is None or cycle < 0 for cycle in cycles):
        raise ValueError(f"column {_CYCLE_COLUMN!r} must contain non-negative integers")
    windows: list[CycleWindow] = []
    start = 0
    for index in range(1, len(cycles) + 1):
        if index == len(cycles) or cycles[index] != cycles[start]:
            windows.append(
                CycleWindow(
                    cycle_index=int(cycles[start]),
                    rows=RowInterval(start_row=start, stop_row_exclusive=index),
                )
            )
            start = index
    return tuple(windows)


def pulse_segments_for_window(
    window: PulseWindow,
    *,
    dataset: DatasetRef,
    segment_id_prefix: NonBlankText,
    row_offset: int = 0,
    cycle_index: int | None = None,
) -> PulseSegments:
    """Bind a detected window to dataset rows; ``row_offset`` maps frame rows to dataset rows."""
    if row_offset < 0:
        raise ValueError("row_offset must be non-negative")

    def segment(
        interval: RowInterval, kind: Literal["rest", "pulse", "relaxation"], suffix: str
    ) -> DataSegment:
        return DataSegment(
            segment_id=f"{segment_id_prefix}:{suffix}",
            dataset=dataset,
            kind=kind,
            start_row=interval.start_row + row_offset,
            stop_row_exclusive=interval.stop_row_exclusive + row_offset,
            cycle_index=cycle_index,
        )

    return PulseSegments(
        baseline=segment(window.baseline, "rest", "baseline") if window.baseline else None,
        pulse=segment(window.pulse, "pulse", "pulse"),
        relaxation=segment(window.relaxation, "relaxation", "relaxation")
        if window.relaxation
        else None,
    )
