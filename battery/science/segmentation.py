"""Reusable segment groupings and detection for pulse and cycling analyses."""

from math import isfinite, ulp
from typing import Literal, Self

import polars as pl
from pydantic import Field, PositiveFloat, model_validator

from battery.domain.base import DomainModel
from battery.domain.dataset import DatasetRef
from battery.domain.segment import DataSegment

_TIME_COLUMN = "test_time_second"
_CURRENT_COLUMN = "current_ampere"
_CYCLE_COLUMN = "cycle_count"
_STEP_COLUMN = "step_count"
_REQUIRED_COLUMNS = (_TIME_COLUMN, _CURRENT_COLUMN)
_TIME_TOLERANCE_S = 1e-9

_CurrentState = Literal["charge", "discharge", "rest"]


class SegmentationSpec(DomainModel):
    """Settings for detecting steps, pulses, and cycles from cycling traces."""

    method_version: Literal["1.0"] = Field(
        default="1.0",
        description="Version of the trace segmentation specification.",
    )
    current_threshold_a: PositiveFloat = Field(
        default=1e-3,
        description=(
            "Absolute current threshold in amperes separating rest (|I| <= threshold) from "
            "active charge/discharge steps."
        ),
    )
    minimum_duration_s: PositiveFloat = Field(
        default=0.5,
        description=(
            "Minimum duration in seconds for a charge or discharge step to be kept as a "
            "candidate pulse."
        ),
    )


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


def _time_tolerance(reference_s: float) -> float:
    return max(_TIME_TOLERANCE_S, 4.0 * ulp(max(1.0, abs(reference_s))))


def _extract_segmentation_columns(
    samples: pl.DataFrame, *, dataset: DatasetRef
) -> tuple[list[float], list[float], list[int | None] | None, list[int | None] | None]:
    if samples.height != dataset.storage.row_count:
        raise ValueError(
            f"samples height ({samples.height}) must match dataset.storage.row_count "
            f"({dataset.storage.row_count})"
        )

    missing = [column for column in _REQUIRED_COLUMNS if column not in samples.columns]
    if missing:
        raise ValueError(f"samples missing required columns: {', '.join(missing)}")

    times = samples.get_column(_TIME_COLUMN).to_list()
    currents = samples.get_column(_CURRENT_COLUMN).to_list()

    for name, values in ((_TIME_COLUMN, times), (_CURRENT_COLUMN, currents)):
        if any(value is None or not isfinite(value) for value in values):
            raise ValueError(f"samples contains null or non-finite values in {name}")

    for previous, current in zip(times, times[1:], strict=False):
        if current < previous:
            raise ValueError(f"samples timestamps in {_TIME_COLUMN} must be non-decreasing")

    cycles: list[int | None] | None = None
    if _CYCLE_COLUMN in samples.columns:
        raw_cycles = samples.get_column(_CYCLE_COLUMN).to_list()
        cycles = [
            int(value)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else None
            for value in raw_cycles
        ]

    steps: list[int | None] | None = None
    if _STEP_COLUMN in samples.columns:
        raw_steps = samples.get_column(_STEP_COLUMN).to_list()
        steps = [
            int(value)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else None
            for value in raw_steps
        ]

    return (
        [float(value) for value in times],
        [float(value) for value in currents],
        cycles,
        steps,
    )


def _classify_current(current_a: float, threshold_a: float) -> _CurrentState:
    if current_a > threshold_a:
        return "charge"
    if current_a < -threshold_a:
        return "discharge"
    return "rest"


def _contiguous_state_runs(
    currents: list[float], threshold_a: float
) -> list[tuple[_CurrentState, int, int]]:
    if not currents:
        return []
    runs: list[tuple[_CurrentState, int, int]] = []
    current_state = _classify_current(currents[0], threshold_a)
    start = 0
    for index in range(1, len(currents)):
        state = _classify_current(currents[index], threshold_a)
        if state != current_state:
            runs.append((current_state, start, index))
            current_state = state
            start = index
    runs.append((current_state, start, len(currents)))
    return runs


def _interval_duration_s(times: list[float], start_row: int, stop_row_exclusive: int) -> float:
    if stop_row_exclusive - start_row < 2:
        return 0.0
    return times[stop_row_exclusive - 1] - times[start_row]


def _uniform_index(values: list[int | None] | None, start: int, stop: int) -> int | None:
    if values is None:
        return None
    first = values[start]
    if first is None:
        return None
    if all(values[row] == first for row in range(start + 1, stop)):
        return first
    return None


def detect_steps(
    samples: pl.DataFrame,
    *,
    dataset: DatasetRef,
    spec: SegmentationSpec,
) -> tuple[DataSegment, ...]:
    """Segment a cycling trace into contiguous charge, discharge, and rest steps."""
    times, currents, cycles, steps = _extract_segmentation_columns(samples, dataset=dataset)
    runs = _contiguous_state_runs(currents, spec.current_threshold_a)

    segments: list[DataSegment] = []
    for run_index, (state, start_row, stop_row) in enumerate(runs, start=1):
        duration_s = _interval_duration_s(times, start_row, stop_row)
        tol_s = _time_tolerance(times[stop_row - 1])
        if duration_s + tol_s < spec.minimum_duration_s:
            continue
        segments.append(
            DataSegment(
                segment_id=f"{dataset.dataset_id}:r{dataset.revision}:step:{run_index}",
                dataset=dataset,
                kind=state,
                start_row=start_row,
                stop_row_exclusive=stop_row,
                cycle_index=_uniform_index(cycles, start_row, stop_row),
                step_index=_uniform_index(steps, start_row, stop_row),
            )
        )
    return tuple(segments)


def detect_pulses(
    samples: pl.DataFrame,
    *,
    dataset: DatasetRef,
    spec: SegmentationSpec,
) -> tuple[PulseSegments, ...]:
    """Detect active current pulses with any immediately adjacent rest baseline and relaxation."""
    times, currents, cycles, steps = _extract_segmentation_columns(samples, dataset=dataset)
    runs = _contiguous_state_runs(currents, spec.current_threshold_a)

    pulses: list[PulseSegments] = []
    pulse_number = 0
    for idx, (state, start_row, stop_row) in enumerate(runs):
        if state == "rest":
            continue
        duration_s = _interval_duration_s(times, start_row, stop_row)
        tol_s = _time_tolerance(times[stop_row - 1])
        if duration_s + tol_s < spec.minimum_duration_s:
            continue

        pulse_number += 1
        prefix = f"{dataset.dataset_id}:r{dataset.revision}:pulse:{pulse_number}"

        baseline: DataSegment | None = None
        if idx > 0 and runs[idx - 1][0] == "rest":
            _, b_start, b_stop = runs[idx - 1]
            baseline = DataSegment(
                segment_id=f"{prefix}:baseline",
                dataset=dataset,
                kind="rest",
                start_row=b_start,
                stop_row_exclusive=b_stop,
                cycle_index=_uniform_index(cycles, b_start, b_stop),
                step_index=_uniform_index(steps, b_start, b_stop),
            )

        pulse = DataSegment(
            segment_id=prefix,
            dataset=dataset,
            kind="pulse",
            start_row=start_row,
            stop_row_exclusive=stop_row,
            cycle_index=_uniform_index(cycles, start_row, stop_row),
            step_index=_uniform_index(steps, start_row, stop_row),
        )

        relaxation: DataSegment | None = None
        if idx + 1 < len(runs) and runs[idx + 1][0] == "rest":
            _, r_start, r_stop = runs[idx + 1]
            relaxation = DataSegment(
                segment_id=f"{prefix}:relaxation",
                dataset=dataset,
                kind="relaxation",
                start_row=r_start,
                stop_row_exclusive=r_stop,
                cycle_index=_uniform_index(cycles, r_start, r_stop),
                step_index=_uniform_index(steps, r_start, r_stop),
            )

        pulses.append(PulseSegments(baseline=baseline, pulse=pulse, relaxation=relaxation))

    return tuple(pulses)


def _detect_cycles_from_column(
    times: list[float],
    cycles: list[int | None],
    *,
    dataset: DatasetRef,
    spec: SegmentationSpec,
) -> tuple[DataSegment, ...]:
    segments: list[DataSegment] = []
    start = 0
    current_cycle = cycles[0]
    for index in range(1, len(cycles) + 1):
        if index == len(cycles) or cycles[index] != current_cycle:
            if current_cycle is not None:
                duration_s = _interval_duration_s(times, start, index)
                tol_s = _time_tolerance(times[index - 1])
                if duration_s + tol_s >= spec.minimum_duration_s:
                    segments.append(
                        DataSegment(
                            segment_id=(
                                f"{dataset.dataset_id}:r{dataset.revision}:cycle:{len(segments) + 1}"
                            ),
                            dataset=dataset,
                            kind="cycle",
                            start_row=start,
                            stop_row_exclusive=index,
                            cycle_index=current_cycle,
                        )
                    )
            if index < len(cycles):
                start = index
                current_cycle = cycles[index]
    return tuple(segments)


def detect_cycles(
    samples: pl.DataFrame,
    *,
    dataset: DatasetRef,
    spec: SegmentationSpec,
) -> tuple[DataSegment, ...]:
    """Detect cycling intervals using cycle_count when available or charge/discharge transitions."""
    times, currents, cycles, _ = _extract_segmentation_columns(samples, dataset=dataset)
    if not times:
        return ()
    if cycles is not None and all(value is not None for value in cycles):
        return _detect_cycles_from_column(times, cycles, dataset=dataset, spec=spec)

    runs = _contiguous_state_runs(currents, spec.current_threshold_a)
    active_runs = [
        (state, start_row, stop_row)
        for state, start_row, stop_row in runs
        if state != "rest"
        and _interval_duration_s(times, start_row, stop_row) + _time_tolerance(times[stop_row - 1])
        >= spec.minimum_duration_s
    ]
    if not active_runs:
        return ()

    first_active_state = active_runs[0][0]
    boundaries: list[int] = [0]
    seen_opposite = False
    for state, start_row, _ in active_runs[1:]:
        if state != first_active_state:
            seen_opposite = True
        elif seen_opposite:
            boundaries.append(start_row)
            seen_opposite = False
    boundaries.append(len(times))

    segments: list[DataSegment] = []
    for cycle_number, (start_row, stop_row) in enumerate(
        zip(boundaries, boundaries[1:], strict=False), start=1
    ):
        duration_s = _interval_duration_s(times, start_row, stop_row)
        tol_s = _time_tolerance(times[stop_row - 1])
        if duration_s + tol_s < spec.minimum_duration_s:
            continue
        segments.append(
            DataSegment(
                segment_id=f"{dataset.dataset_id}:r{dataset.revision}:cycle:{cycle_number}",
                dataset=dataset,
                kind="cycle",
                start_row=start_row,
                stop_row_exclusive=stop_row,
                cycle_index=cycle_number,
            )
        )
    return tuple(segments)


class RowInterval(DomainModel):
    """A non-empty, zero-based half-open row interval in a sample frame."""

    start_row: int = Field(ge=0, strict=True)
    stop_row_exclusive: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def _validate_order(self) -> Self:
        if self.start_row >= self.stop_row_exclusive:
            raise ValueError("start_row must be less than stop_row_exclusive")
        return self


class CycleWindow(DomainModel):
    """Contiguous rows that share one recorded cycle index."""

    cycle_index: int = Field(ge=0, strict=True)
    rows: RowInterval


def recorded_cycle_windows(samples: pl.DataFrame) -> tuple[CycleWindow, ...]:
    """Group contiguous rows by the recorded ``cycle_count`` channel in original row order."""
    if samples.is_empty():
        return ()
    if _CYCLE_COLUMN not in samples.columns:
        raise ValueError(f"samples are missing required column {_CYCLE_COLUMN!r}")
    cycles = samples.get_column(_CYCLE_COLUMN).to_list()
    if not samples.schema[_CYCLE_COLUMN].is_integer() or any(
        cycle is None or cycle < 0 for cycle in cycles
    ):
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
