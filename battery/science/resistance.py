"""DC resistance method configuration and pure pulse calculation kernel."""

from bisect import bisect_left
from math import isfinite, ulp
from typing import Literal

import polars as pl
from pydantic import Field, PositiveFloat

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning
from battery.science.segmentation import PulseSegments

_TIME_COLUMN = "test_time_second"
_VOLTAGE_COLUMN = "voltage_volt"
_CURRENT_COLUMN = "current_ampere"
_TEMPERATURE_COLUMN = "ambient_temperature_celsius"
_REQUIRED_COLUMNS = (_TIME_COLUMN, _VOLTAGE_COLUMN, _CURRENT_COLUMN)
_TIME_TOLERANCE_S = 1e-9

DCRQuality = Literal["valid", "suspect"]


class DCRSpec(DomainModel):
    """Settings for estimating DC resistance from a current pulse."""

    method_version: Literal["1.0"] = Field(
        default="1.0",
        description="Version of the DC resistance calculation specification.",
    )
    measurement_times_s: tuple[PositiveFloat, ...] = Field(
        default=(0.1, 1.0, 10.0),
        min_length=1,
        description=(
            "Elapsed seconds after pulse onset at which to evaluate R = |dV / dI| "
            "(for example [0.1, 1.0, 10.0]; times exceeding pulse duration are excluded)."
        ),
    )
    baseline_window_s: PositiveFloat = Field(
        default=1.0,
        description=(
            "Duration in seconds immediately before pulse onset used to compute the "
            "pre-pulse reference voltage and current."
        ),
    )
    minimum_current_change_a: PositiveFloat = Field(
        default=0.1,
        description=(
            "Minimum absolute current step |dI| in amperes required to treat a pulse as "
            "valid; smaller steps are excluded as insufficient_current_step."
        ),
    )
    interpolation: Literal["linear", "nearest"] = Field(
        default="linear",
        description=(
            "Method used to evaluate voltage and current when no sample lands exactly on "
            "a requested measurement_time_s ('linear' or 'nearest')."
        ),
    )
    maximum_interpolation_gap_s: PositiveFloat = Field(
        default=0.2,
        description=(
            "Maximum allowed time gap in seconds between bracketing samples for "
            "interpolation; larger gaps fail with insufficient_sampling."
        ),
    )
    normalize_by_area: bool = Field(
        default=False,
        description=(
            "When true, also compute area-specific resistance (ohm*cm^2) using the cell "
            "design's positive electrode active_area_cm2; fails with missing_active_area "
            "if area metadata is absent."
        ),
    )


class DCREstimate(DomainModel):
    """Pure numerical DC resistance estimate for one requested elapsed time."""

    measurement_time_s: PositiveFloat
    delta_voltage_v: float
    delta_current_a: float
    resistance_ohm: float
    area_specific_resistance_ohm_cm2: float | None = None
    temperature_c: float | None = None
    quality: DCRQuality = "valid"
    diagnostics: tuple[AnalysisWarning, ...] = ()


class DCRUnavailable(DomainModel):
    """Structured diagnostic outcome when DC resistance cannot be computed for a time."""

    measurement_time_s: PositiveFloat
    diagnostics: tuple[AnalysisWarning, ...] = Field(min_length=1)
    segments: PulseSegments | None = None


class DCRMeasurement(DomainModel):
    """Provenance-linked DC resistance measurement tied to its source pulse segments."""

    segments: PulseSegments
    estimate: DCREstimate
    soc: float | None = Field(default=None, ge=0.0, le=1.0)


DCRAttempt = DCREstimate | DCRUnavailable
DCRProvenanceOutcome = DCRMeasurement | DCRUnavailable


def _extract_columns(
    samples: pl.DataFrame, *, label: str
) -> tuple[list[float], list[float], list[float], list[float | None] | None]:
    missing = [column for column in _REQUIRED_COLUMNS if column not in samples.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {', '.join(missing)}")

    times = samples.get_column(_TIME_COLUMN).to_list()
    voltages = samples.get_column(_VOLTAGE_COLUMN).to_list()
    currents = samples.get_column(_CURRENT_COLUMN).to_list()

    for name, values in (
        (_TIME_COLUMN, times),
        (_VOLTAGE_COLUMN, voltages),
        (_CURRENT_COLUMN, currents),
    ):
        if any(value is None or not isfinite(value) for value in values):
            raise ValueError(f"{label} contains null or non-finite values in {name}")

    for previous, current in zip(times, times[1:], strict=False):
        if current < previous:
            raise ValueError(f"{label} timestamps in {_TIME_COLUMN} must be non-decreasing")

    temperatures: list[float | None] | None = None
    if _TEMPERATURE_COLUMN in samples.columns:
        raw_temps = samples.get_column(_TEMPERATURE_COLUMN).to_list()
        temperatures = [
            float(value) if value is not None and isfinite(value) else None for value in raw_temps
        ]
    return (
        [float(value) for value in times],
        [float(value) for value in voltages],
        [float(value) for value in currents],
        temperatures,
    )


def _unavailable_for_all(spec: DCRSpec, warning: AnalysisWarning) -> tuple[DCRUnavailable, ...]:
    return tuple(
        DCRUnavailable(measurement_time_s=elapsed_s, diagnostics=(warning,))
        for elapsed_s in spec.measurement_times_s
    )


def _time_tolerance(reference_s: float) -> float:
    return max(_TIME_TOLERANCE_S, 4.0 * ulp(max(1.0, abs(reference_s))))


def _compute_baseline(
    baseline_samples: pl.DataFrame | None,
    *,
    onset_time_s: float,
    spec: DCRSpec,
) -> tuple[float, float] | AnalysisWarning:
    if baseline_samples is None or baseline_samples.is_empty():
        return AnalysisWarning(
            code="missing_baseline",
            severity="error",
            message="Pre-pulse baseline samples are required to estimate DC resistance.",
        )

    times, voltages, currents, _ = _extract_columns(baseline_samples, label="baseline_samples")
    tol_s = _time_tolerance(onset_time_s)
    window_start_s = onset_time_s - spec.baseline_window_s

    # Use half-open [t_0 - baseline_window_s, t_0) with ULP-scaled tolerance for large timestamps.
    window_indices = [
        index
        for index, timestamp in enumerate(times)
        if window_start_s - tol_s <= timestamp < onset_time_s - tol_s
    ]
    if not window_indices:
        return AnalysisWarning(
            code="incomplete_baseline",
            severity="error",
            message=(
                f"No baseline samples found in [{window_start_s:.6g}, {onset_time_s:.6g}) s "
                f"before pulse onset."
            ),
        )

    earliest_s = times[window_indices[0]]
    latest_s = times[window_indices[-1]]
    leading_gap_s = earliest_s - window_start_s
    trailing_gap_s = onset_time_s - latest_s
    internal_gaps = [
        times[right] - times[left]
        for left, right in zip(window_indices, window_indices[1:], strict=False)
    ]
    max_internal_gap_s = max(internal_gaps, default=0.0)
    max_gap_s = spec.maximum_interpolation_gap_s + tol_s
    if leading_gap_s > max_gap_s or trailing_gap_s > max_gap_s or max_internal_gap_s > max_gap_s:
        return AnalysisWarning(
            code="incomplete_baseline",
            severity="error",
            message=(
                f"Baseline window [{window_start_s:.6g}, {onset_time_s:.6g}) s is incompletely "
                f"covered (available [{earliest_s:.6g}, {latest_s:.6g}] s, "
                f"max internal gap {max_internal_gap_s:.6g} s)."
            ),
        )

    count = len(window_indices)
    mean_voltage_v = sum(voltages[index] for index in window_indices) / count
    mean_current_a = sum(currents[index] for index in window_indices) / count
    return mean_voltage_v, mean_current_a


def _interpolate_temperature(
    temperatures: list[float | None] | None,
    left: int,
    right: int,
    weight: float,
) -> float | None:
    if temperatures is None:
        return None
    left_temp = temperatures[left]
    right_temp = temperatures[right]
    if left_temp is None or right_temp is None:
        return None
    return left_temp + weight * (right_temp - left_temp)


def _sample_at_target(
    times: list[float],
    voltages: list[float],
    currents: list[float],
    temperatures: list[float | None] | None,
    *,
    target_time_s: float,
    spec: DCRSpec,
) -> tuple[float, float, float | None] | AnalysisWarning:
    tol_s = _time_tolerance(max(abs(target_time_s), abs(times[-1])))
    if target_time_s - times[-1] > tol_s:
        return AnalysisWarning(
            code="truncated_pulse",
            severity="error",
            message=(
                f"Pulse ends at {times[-1]:.6g} s before requested target time "
                f"{target_time_s:.6g} s."
            ),
        )

    index = bisect_left(times, target_time_s)
    if index < len(times) and abs(times[index] - target_time_s) <= tol_s:
        temp = temperatures[index] if temperatures is not None else None
        return voltages[index], currents[index], temp
    if index > 0 and abs(times[index - 1] - target_time_s) <= tol_s:
        temp = temperatures[index - 1] if temperatures is not None else None
        return voltages[index - 1], currents[index - 1], temp

    left = index - 1
    right = index
    gap_s = times[right] - times[left]

    if spec.interpolation == "linear":
        if gap_s - spec.maximum_interpolation_gap_s > tol_s:
            return AnalysisWarning(
                code="excessive_interpolation_gap",
                severity="error",
                message=(
                    f"Sampling gap of {gap_s:.6g} s across target time {target_time_s:.6g} s "
                    f"exceeds maximum_interpolation_gap_s ({spec.maximum_interpolation_gap_s} s)."
                ),
            )
        weight = (target_time_s - times[left]) / gap_s
        voltage_v = voltages[left] + weight * (voltages[right] - voltages[left])
        current_a = currents[left] + weight * (currents[right] - currents[left])
        temp = _interpolate_temperature(temperatures, left, right, weight)
        return voltage_v, current_a, temp

    left_distance_s = target_time_s - times[left]
    right_distance_s = times[right] - target_time_s
    nearest = left if left_distance_s <= right_distance_s else right
    nearest_distance_s = min(left_distance_s, right_distance_s)
    if nearest_distance_s - spec.maximum_interpolation_gap_s > tol_s:
        return AnalysisWarning(
            code="excessive_interpolation_gap",
            severity="error",
            message=(
                f"Nearest sample is {nearest_distance_s:.6g} s from target time "
                f"{target_time_s:.6g} s, exceeding maximum_interpolation_gap_s "
                f"({spec.maximum_interpolation_gap_s} s)."
            ),
        )
    temp = temperatures[nearest] if temperatures is not None else None
    return voltages[nearest], currents[nearest], temp


def calculate_dcr(
    pulse_samples: pl.DataFrame,
    *,
    baseline_samples: pl.DataFrame | None = None,
    spec: DCRSpec,
    active_area_cm2: float | None = None,
) -> tuple[DCRAttempt, ...]:
    """Estimate DC resistance at each configured elapsed time after pulse onset.

    Assumes canonical charging-positive stored current: both charge (+delta_I, +delta_V)
    and discharge (-delta_I, -delta_V) pulses yield positive resistance = delta_V / delta_I.
    Pulse onset t_0 is the first timestamp of pulse_samples, and the baseline window is
    [t_0 - spec.baseline_window_s, t_0) with full coverage required.
    """
    if active_area_cm2 is not None and (not isfinite(active_area_cm2) or active_area_cm2 <= 0.0):
        raise ValueError("active_area_cm2 must be a finite positive number")

    if pulse_samples.is_empty():
        return _unavailable_for_all(
            spec,
            AnalysisWarning(
                code="empty_pulse",
                severity="error",
                message="Pulse sample table is empty.",
            ),
        )

    times, voltages, currents, temperatures = _extract_columns(pulse_samples, label="pulse_samples")

    if spec.normalize_by_area and active_area_cm2 is None:
        return _unavailable_for_all(
            spec,
            AnalysisWarning(
                code="missing_active_area",
                severity="error",
                message="normalize_by_area=True requires an explicit positive active_area_cm2.",
            ),
        )

    onset_time_s = times[0]
    baseline = _compute_baseline(baseline_samples, onset_time_s=onset_time_s, spec=spec)
    if isinstance(baseline, AnalysisWarning):
        return _unavailable_for_all(spec, baseline)
    baseline_voltage_v, baseline_current_a = baseline

    outcomes: list[DCRAttempt] = []
    for elapsed_s in spec.measurement_times_s:
        sampled = _sample_at_target(
            times,
            voltages,
            currents,
            temperatures,
            target_time_s=onset_time_s + elapsed_s,
            spec=spec,
        )
        if isinstance(sampled, AnalysisWarning):
            outcomes.append(DCRUnavailable(measurement_time_s=elapsed_s, diagnostics=(sampled,)))
            continue

        pulse_voltage_v, pulse_current_a, temperature_c = sampled
        delta_voltage_v = pulse_voltage_v - baseline_voltage_v
        delta_current_a = pulse_current_a - baseline_current_a

        if abs(delta_current_a) < spec.minimum_current_change_a:
            outcomes.append(
                DCRUnavailable(
                    measurement_time_s=elapsed_s,
                    diagnostics=(
                        AnalysisWarning(
                            code="insufficient_current_change",
                            severity="error",
                            message=(
                                f"|delta_current_a| ({abs(delta_current_a):.6g} A) is below "
                                f"minimum_current_change_a ({spec.minimum_current_change_a} A)."
                            ),
                        ),
                    ),
                )
            )
            continue

        resistance_ohm = delta_voltage_v / delta_current_a
        diagnostics: tuple[AnalysisWarning, ...] = ()
        quality: DCRQuality = "valid"
        if resistance_ohm <= 0.0:
            quality = "suspect"
            diagnostics = (
                AnalysisWarning(
                    code="non_positive_resistance",
                    severity="warning",
                    message=f"Computed non-positive resistance ({resistance_ohm:.6g} ohm).",
                ),
            )

        asr = (
            resistance_ohm * active_area_cm2
            if spec.normalize_by_area and active_area_cm2 is not None
            else None
        )
        outcomes.append(
            DCREstimate(
                measurement_time_s=elapsed_s,
                delta_voltage_v=delta_voltage_v,
                delta_current_a=delta_current_a,
                resistance_ohm=resistance_ohm,
                area_specific_resistance_ohm_cm2=asr,
                temperature_c=temperature_c,
                quality=quality,
                diagnostics=diagnostics,
            )
        )

    return tuple(outcomes)


def attach_dcr_provenance(
    attempts: tuple[DCRAttempt, ...],
    *,
    segments: PulseSegments,
    soc: float | None = None,
) -> tuple[DCRProvenanceOutcome, ...]:
    """Wrap pure DCR attempts with PulseSegments provenance for downstream reporting."""
    if soc is not None and (not isfinite(soc) or not 0.0 <= soc <= 1.0):
        raise ValueError("soc must be a finite value in [0, 1]")
    wrapped: list[DCRProvenanceOutcome] = []
    for attempt in attempts:
        if isinstance(attempt, DCREstimate):
            wrapped.append(DCRMeasurement(segments=segments, estimate=attempt, soc=soc))
        else:
            wrapped.append(
                DCRUnavailable(
                    measurement_time_s=attempt.measurement_time_s,
                    diagnostics=attempt.diagnostics,
                    segments=segments,
                )
            )
    return tuple(wrapped)
