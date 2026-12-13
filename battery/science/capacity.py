"""Integrate charging-positive current over one recorded cycling interval."""

from math import isfinite, ulp
from typing import Literal

import polars as pl
from pydantic import Field, PositiveFloat

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning

_TIME_COLUMN = "test_time_second"
_CURRENT_COLUMN = "current_ampere"
_STEP_COLUMN = "step_count"
_SECONDS_PER_HOUR = 3600.0


class CapacitySpec(DomainModel):
    """Sampling and current thresholds for the step-aware trapezoidal method."""

    method_version: Literal["1.0"] = Field(
        default="1.0",
        description="Version identifier of the cycle capacity integration method.",
    )
    integration_rule: Literal["step_aware_trapezoid"] = Field(
        default="step_aware_trapezoid",
        description="Numerical quadrature rule applied to current-time intervals.",
    )
    maximum_gap_s: PositiveFloat = Field(
        default=60.0,
        description="Maximum allowed interval gap in seconds before rejecting a cycle.",
    )
    current_threshold_a: PositiveFloat = Field(
        default=0.001,
        description=(
            "Current magnitude threshold in amperes separating rest from active charge or discharge."
        ),
    )


class CycleCapacity(DomainModel):
    """Observed phase capacities and time-weighted discharge current for one cycle."""

    charge_capacity_ah: PositiveFloat | None = None
    discharge_capacity_ah: PositiveFloat | None = None
    mean_discharge_current_a: PositiveFloat | None = None
    nominal_capacity_ah: PositiveFloat | None = None
    discharge_c_rate: PositiveFloat | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()


def _diagnostic(code: str, message: str) -> AnalysisWarning:
    return AnalysisWarning(code=code, severity="warning", message=message)


def _interval_areas(left_a: float, right_a: float, seconds: float) -> tuple[float, float, float]:
    """Return charge A·s, discharge A·s, and elapsed discharge seconds."""
    if left_a >= 0.0 and right_a >= 0.0:
        return (left_a + right_a) * seconds / 2.0, 0.0, 0.0
    if left_a <= 0.0 and right_a <= 0.0:
        return 0.0, -(left_a + right_a) * seconds / 2.0, seconds

    # Across a linear sign change, integrate the two triangles on either side of zero.
    positive_a = max(left_a, right_a)
    negative_a = -min(left_a, right_a)
    discharge_s = seconds * negative_a / (positive_a + negative_a)
    return positive_a * (seconds - discharge_s) / 2.0, negative_a * discharge_s / 2.0, discharge_s


def calculate_cycle_capacity(
    samples: pl.DataFrame,
    *,
    spec: CapacitySpec,
    at_trace_start: bool = False,
    at_trace_end: bool = False,
    previous_current_a: float | None = None,
    next_current_a: float | None = None,
    nominal_capacity_ah: float | None = None,
) -> CycleCapacity:
    """Integrate only observed intervals inside a caller-selected cycle.

    At a step_count transition, hold the previous current up to the next timestamp.
    Otherwise use linear interpolation. Duplicate timestamps have zero area.
    """
    if nominal_capacity_ah is not None and (
        not isfinite(nominal_capacity_ah) or nominal_capacity_ah <= 0.0
    ):
        raise ValueError("nominal_capacity_ah must be finite and positive")
    missing = {_TIME_COLUMN, _CURRENT_COLUMN} - set(samples.columns)
    if missing:
        raise ValueError(f"missing required capacity columns: {', '.join(sorted(missing))}")
    times = samples[_TIME_COLUMN].to_list()
    currents = samples[_CURRENT_COLUMN].to_list()
    if any(value is None or not isfinite(value) for value in (*times, *currents)):
        raise ValueError("capacity samples must contain finite time and current")
    intervals = [right - left for left, right in zip(times, times[1:], strict=False)]
    if any(seconds < 0.0 for seconds in intervals):
        raise ValueError("capacity sample times must be non-decreasing")
    if not intervals or max(intervals) == 0.0:
        return CycleCapacity(
            diagnostics=(_diagnostic("no_elapsed_time", "Cycle requires positive elapsed time."),)
        )
    gap_s = max(intervals)
    time_tolerance_s = 4.0 * ulp(max(abs(times[0]), abs(times[-1]), spec.maximum_gap_s))
    if gap_s - spec.maximum_gap_s > time_tolerance_s:
        return CycleCapacity(
            diagnostics=(
                _diagnostic(
                    "capacity_sampling_gap",
                    f"Cycle sample gap of {gap_s:.6g} s exceeds {spec.maximum_gap_s:g} s.",
                ),
            )
        )

    steps = samples[_STEP_COLUMN].to_list() if _STEP_COLUMN in samples.columns else None
    active = [value if abs(value) > spec.current_threshold_a else 0.0 for value in currents]
    charge_as = discharge_as = discharge_s = 0.0
    for index, seconds in enumerate(intervals):
        left_a, right_a = active[index : index + 2]
        if steps is not None:
            left_step, right_step = steps[index : index + 2]
            if left_step is not None and right_step is not None and left_step != right_step:
                right_a = left_a
        charge, discharge, duration = _interval_areas(left_a, right_a, seconds)
        charge_as += charge
        discharge_as += discharge
        discharge_s += duration

    open_currents = []
    if (at_trace_start and times[0] > 0.0) or (
        previous_current_a is not None
        and abs(previous_current_a) > spec.current_threshold_a
        and previous_current_a * active[0] > 0.0
    ):
        open_currents.append(active[0])
    if at_trace_end or (
        next_current_a is not None
        and abs(next_current_a) > spec.current_threshold_a
        and next_current_a * active[-1] > 0.0
    ):
        open_currents.append(active[-1])
    diagnostics = []
    if any(value > 0.0 for value in open_currents):
        diagnostics.append(_diagnostic("truncated_charge", "Charge crosses a cycle or trace edge."))
        charge_as = 0.0
    elif charge_as == 0.0:
        diagnostics.append(_diagnostic("missing_charge", "No measurable charge phase."))
    if any(value < 0.0 for value in open_currents):
        diagnostics.append(
            _diagnostic("truncated_discharge", "Discharge crosses a cycle or trace edge.")
        )
        discharge_as = 0.0
    elif discharge_as == 0.0:
        diagnostics.append(_diagnostic("missing_discharge", "No measurable discharge phase."))

    mean_discharge_a = discharge_as / discharge_s if discharge_as > 0.0 else None
    return CycleCapacity(
        charge_capacity_ah=charge_as / _SECONDS_PER_HOUR if charge_as > 0.0 else None,
        discharge_capacity_ah=discharge_as / _SECONDS_PER_HOUR if discharge_as > 0.0 else None,
        mean_discharge_current_a=mean_discharge_a,
        nominal_capacity_ah=nominal_capacity_ah,
        discharge_c_rate=(
            mean_discharge_a / nominal_capacity_ah
            if mean_discharge_a is not None and nominal_capacity_ah is not None
            else None
        ),
        diagnostics=tuple(diagnostics),
    )
