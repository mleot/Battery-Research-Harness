"""Per-cycle charge, energy, and coulombic efficiency from explicit cycling samples."""

from math import isfinite
from typing import Literal

import polars as pl
from pydantic import Field, NonNegativeFloat, PositiveFloat

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning
from battery.science.segmentation import RowInterval, recorded_cycle_windows

_TIME_COLUMN = "test_time_second"
_VOLTAGE_COLUMN = "voltage_volt"
_CURRENT_COLUMN = "current_ampere"
_CYCLE_COLUMN = "cycle_count"
_SECONDS_PER_HOUR = 3600.0

IntegrationRule = Literal["zero_order_hold", "trapezoid"]


class CapacitySpec(DomainModel):
    """Settings for integrating current and power over each recorded cycle.

    ``zero_order_hold`` treats each logged current and power as held until the next sample. It is
    exact for piecewise-constant current logged at each step start, as cyclers do for
    constant-current steps. ``trapezoid`` averages adjacent samples and suits smoothly varying
    current (for example a constant-voltage taper) but smears the current across an unlogged
    step boundary by up to half a sampling interval.
    """

    method_version: Literal["1.0"] = Field(
        default="1.0", description="Cycle integration method version."
    )
    integration_rule: IntegrationRule = Field(
        default="zero_order_hold", description="Interpolation rule between consecutive samples."
    )
    maximum_gap_s: PositiveFloat = Field(
        default=60.0, description="Largest sampling interval accepted inside a cycle."
    )


class CycleMetrics(DomainModel):
    """Integrated throughput for one recorded cycle, with the source rows it used.

    Capacities and energies are magnitudes in Ah and Wh. Charge integrates positive
    (charging) current and discharge integrates negative current, per the canonical convention.
    """

    cycle_index: int = Field(ge=0, strict=True)
    rows: RowInterval
    charge_capacity_ah: NonNegativeFloat | None = None
    discharge_capacity_ah: NonNegativeFloat | None = None
    charge_energy_wh: NonNegativeFloat | None = None
    discharge_energy_wh: NonNegativeFloat | None = None
    coulombic_efficiency: NonNegativeFloat | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()


def _required_values(samples: pl.DataFrame, name: str) -> list[float]:
    values = samples.get_column(name).to_list()
    if any(value is None or not isfinite(value) for value in values):
        raise ValueError(f"column {name!r} must contain only finite values")
    return values


def _integrate(
    times: list[float], values: list[float], first: int, last: int, rule: IntegrationRule
) -> float:
    """Integrate a non-negative signal over intervals (i, i + 1) for i in [first, last)."""
    total = 0.0
    for index in range(first, last):
        interval_s = times[index + 1] - times[index]
        if rule == "zero_order_hold":
            total += values[index] * interval_s
        else:
            total += 0.5 * (values[index] + values[index + 1]) * interval_s
    return total


def calculate_cycle_metrics(
    samples: pl.DataFrame, *, spec: CapacitySpec
) -> tuple[CycleMetrics, ...]:
    """Integrate charge and energy for every contiguous run of the ``cycle_count`` channel.

    Each cycle owns the intervals from its first row up to the first row of the next cycle, so the
    interval spanning a cycle boundary is attributed to the earlier cycle. A missing cycle channel
    returns a single ``missing_cycle_index`` diagnostic instead of guessing cycle boundaries.
    """
    missing = [
        name
        for name in (_TIME_COLUMN, _VOLTAGE_COLUMN, _CURRENT_COLUMN)
        if name not in samples.columns
    ]
    if missing:
        raise ValueError(f"samples are missing required columns: {', '.join(missing)}")
    if samples.is_empty():
        return ()
    if _CYCLE_COLUMN not in samples.columns:
        return (
            CycleMetrics(
                cycle_index=0,
                rows=RowInterval(start_row=0, stop_row_exclusive=samples.height),
                diagnostics=(
                    AnalysisWarning(
                        code="missing_cycle_index",
                        severity="error",
                        message=f"Per-cycle capacity requires the {_CYCLE_COLUMN!r} channel.",
                    ),
                ),
            ),
        )

    times = _required_values(samples, _TIME_COLUMN)
    voltages = _required_values(samples, _VOLTAGE_COLUMN)
    currents = _required_values(samples, _CURRENT_COLUMN)
    if any(right < left for left, right in zip(times, times[1:], strict=False)):
        raise ValueError(f"column {_TIME_COLUMN!r} must be non-decreasing")

    charge_current = [max(current, 0.0) for current in currents]
    discharge_current = [max(-current, 0.0) for current in currents]
    power = [voltage * current for voltage, current in zip(voltages, currents, strict=True)]
    charge_power = [max(watts, 0.0) for watts in power]
    discharge_power = [max(-watts, 0.0) for watts in power]

    metrics: list[CycleMetrics] = []
    for window in recorded_cycle_windows(samples):
        first = window.rows.start_row
        last = min(window.rows.stop_row_exclusive, samples.height - 1)
        largest_gap_s = max(
            (times[index + 1] - times[index] for index in range(first, last)), default=0.0
        )
        if largest_gap_s > spec.maximum_gap_s:
            metrics.append(
                CycleMetrics(
                    cycle_index=window.cycle_index,
                    rows=window.rows,
                    diagnostics=(
                        AnalysisWarning(
                            code="excessive_sampling_gap",
                            severity="error",
                            message=(
                                f"Cycle {window.cycle_index} has a {largest_gap_s:.6g} s sampling "
                                f"gap above maximum_gap_s ({spec.maximum_gap_s} s)."
                            ),
                        ),
                    ),
                )
            )
            continue

        rule = spec.integration_rule
        charge_ah = _integrate(times, charge_current, first, last, rule) / _SECONDS_PER_HOUR
        discharge_ah = _integrate(times, discharge_current, first, last, rule) / _SECONDS_PER_HOUR
        diagnostics: tuple[AnalysisWarning, ...] = ()
        efficiency = None
        if charge_ah > 0.0:
            efficiency = discharge_ah / charge_ah
        else:
            diagnostics = (
                AnalysisWarning(
                    code="no_charge_throughput",
                    severity="info",
                    message=f"Cycle {window.cycle_index} has no charge; efficiency is undefined.",
                ),
            )
        metrics.append(
            CycleMetrics(
                cycle_index=window.cycle_index,
                rows=window.rows,
                charge_capacity_ah=charge_ah,
                discharge_capacity_ah=discharge_ah,
                charge_energy_wh=_integrate(times, charge_power, first, last, rule)
                / _SECONDS_PER_HOUR,
                discharge_energy_wh=_integrate(times, discharge_power, first, last, rule)
                / _SECONDS_PER_HOUR,
                coulombic_efficiency=efficiency,
                diagnostics=diagnostics,
            )
        )
    return tuple(metrics)
