"""Cycle eligibility and instrument checks for the single pinned Sandia LFP study."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Literal

import polars as pl

from battery.science.capacity import CapacitySpec

CycleFamily = Literal["capacity_check", "aging", "double_discharge", "unavailable"]
CHECK_CURRENT_MAX_A = 0.8


@dataclass(frozen=True)
class CycleObservation:
    discharge_runs: int
    counter_max_ah: float | None
    last_discharge_v: float | None = None

    def family(self, *, usable: bool, mean_discharge_current_a: float | None) -> CycleFamily:
        """Separate the two known rates only for a single observed discharge run."""
        if not usable:
            return "unavailable"
        if self.discharge_runs == 2:
            return "double_discharge"
        if self.discharge_runs != 1 or mean_discharge_current_a is None:
            raise ValueError("expected one or two discharge runs for a usable Sandia cycle")
        return "capacity_check" if mean_discharge_current_a < CHECK_CURRENT_MAX_A else "aging"


def cycle_observations(samples: pl.DataFrame, *, spec: CapacitySpec) -> dict[int, CycleObservation]:
    """Count contiguous loaded runs within each Cycle_Index in original sample order."""
    discharge = pl.col("current_ampere") < -spec.current_threshold_a
    starts = discharge & ~discharge.shift(1, fill_value=False)
    grouped = samples.group_by("cycle_count", maintain_order=True).agg(
        starts.sum().alias("runs"),
        pl.col("discharging_capacity_ah").max().alias("counter"),
        pl.col("voltage_volt").filter(discharge).last().alias("endpoint"),
    )
    return {
        cycle: CycleObservation(runs, counter, endpoint)
        for cycle, runs, counter, endpoint in grouped.iter_rows()
    }


def endpoint_comparison(
    observations: Mapping[int, CycleObservation], cycles: Sequence[int], *, cycle: int
) -> tuple[float, float]:
    """Compare the specified final loaded voltage with the largest of the other endpoints."""
    endpoints = {index: observations[index].last_discharge_v for index in cycles}
    if (
        cycle not in endpoints
        or len(endpoints) < 2
        or any(value is None or not isfinite(value) for value in endpoints.values())
    ):
        raise ValueError("expected a loaded endpoint for each compared cycle")
    selected = endpoints.pop(cycle)
    other_max = max(endpoints.values())
    if selected <= other_max:
        raise ValueError("specified atypical endpoint must exceed all other compared endpoints")
    return selected, other_max


@dataclass(frozen=True)
class CounterComparison:
    """Integrated capacity minus the within-cycle instrument maximum, in Ah."""

    differences_ah: dict[int, float]
    counter_retention: float

    def summary(self) -> dict[str, float | int]:
        offsets = self.differences_ah.values()
        return {
            "cycle_count": len(offsets),
            "minimum_difference_ah": min(offsets),
            "median_difference_ah": median(offsets),
            "maximum_difference_ah": max(offsets),
            "counter_retention": self.counter_retention,
        }


def compare_counters(
    integrated_ah: Mapping[int, float], observations: Mapping[int, CycleObservation]
) -> CounterComparison:
    """Use the same cycles for both methods. Neither measure is a reference standard."""
    if not integrated_ah:
        raise ValueError("comparison requires at least one eligible cycle")
    differences = {}
    counters = []
    for cycle, value in sorted(integrated_ah.items()):
        counter = observations[cycle].counter_max_ah
        if counter is None or not all(isfinite(q) and q > 0 for q in (value, counter)):
            raise ValueError("expected positive finite integrated and instrument capacity")
        differences[cycle] = value - counter
        counters.append(counter)
    return CounterComparison(differences, counters[-1] / counters[0])


def fitted_capacity_ah(
    cycles: Sequence[float], *, intercept_ah: float, slope_ah_per_cycle: float
) -> list[float]:
    """Evaluate the fitted line at the observed cycle indices, preserving skipped cycles."""
    return [intercept_ah + slope_ah_per_cycle * cycle for cycle in cycles]
