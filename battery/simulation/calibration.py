"""Cell-level discharge calibration relative to the nominal Chen2020 SPMe."""

from typing import Literal, Self

import numpy as np
import polars as pl
from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.protocol import ProtocolProgram
from battery.science.capacity import CapacitySpec, calculate_cycle_capacity
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator

FULL = 0.999999
NOMINAL_AH = 5.0


def withdrawn_ah(time_s: tuple[float, ...], current_a: tuple[float, ...]) -> np.ndarray:
    """Cumulative charge removed under linear interpolation of charging-positive knots."""
    t, i = np.asarray(time_s), np.asarray(current_a)
    if (
        t.ndim != 1
        or i.shape != t.shape
        or len(t) < 2
        or not np.isfinite([t, i]).all()
        or t[0] != 0
        or np.any(np.diff(t) <= 0)
        or np.any(i >= 0)
    ):
        raise ValueError("require aligned discharge samples from zero with increasing times")
    return np.r_[0.0, np.cumsum(-np.diff(t) * (i[1:] + i[:-1]) / 7200)]


class Discharge(DomainModel):
    time_s: tuple[float, ...] = Field(min_length=32, max_length=4096)
    current_a: tuple[float, ...] = Field(description="Discharge is negative in amperes.")
    voltage_v: tuple[float, ...]
    temperature_c: float = Field(ge=20, le=30)
    rested_voltage_v: float = Field(ge=4.10, le=4.23)
    rest_s: float = Field(ge=3600)

    @model_validator(mode="after")
    def complete(self) -> Self:
        withdrawn_ah(self.time_s, self.current_a)
        if (
            len(self.voltage_v) != len(self.time_s)
            or not all(2.4 <= v <= 4.25 for v in self.voltage_v)
            or self.voltage_v[-1] > 2.55
            or self.voltage_v[0] < 3.9
        ):
            raise ValueError("require aligned complete LG M50 discharges through the 2.5 V cutoff")
        if max(np.diff(self.time_s)) > 60 or np.ptp(self.current_a) > 0.03 * abs(
            np.mean(self.current_a)
        ):
            raise ValueError("require constant discharge with gaps at most 60 seconds")
        return self


class CalibrationSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    cell_id: NonBlankText
    source_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    slow: Discharge
    fast: Discharge
    grid_points: int = Field(default=37, ge=10, le=91)

    @model_validator(mode="after")
    def compatible(self) -> Self:
        if (
            not 0.3 <= -np.mean(self.slow.current_a) <= 0.7
            or not 1.5 <= -np.mean(self.fast.current_a) <= 3
        ):
            raise ValueError("require separated LG M50 currents near C/10 and C/2")
        if (
            abs(self.slow.temperature_c - self.fast.temperature_c) > 2
            or abs(self.slow.rested_voltage_v - self.fast.rested_voltage_v) > 0.02
        ):
            raise ValueError("require matched starting temperatures and rested voltages")
        return self


class CellCurve(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    cell_id: NonBlankText
    source_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    capacity_ah: float = Field(ge=4, le=5.5)
    temperature_c: float = Field(ge=20, le=30)
    discharge_range_a: tuple[float, float]
    soc: tuple[float, ...] = Field(min_length=2, max_length=91)
    quasi_ocv_v: tuple[float, ...]
    effective_resistance_ohm: tuple[float, ...]
    ocv_shift_v: tuple[float, ...]
    resistance_shift_ohm: tuple[float, ...]
    constant_shift_v: float = Field(ge=-0.5, le=0.5)

    @model_validator(mode="after")
    def check_curve(self) -> Self:
        if not all(
            len(x) == len(self.soc)
            for x in (
                self.quasi_ocv_v,
                self.effective_resistance_ohm,
                self.ocv_shift_v,
                self.resistance_shift_ohm,
            )
        ):
            raise ValueError("all calibration arrays must share a grid")
        if (
            self.soc[0] < 0
            or self.soc[-1] != 1
            or np.any(np.diff(self.soc) <= 0)
            or np.any(np.diff(self.quasi_ocv_v) <= 0)
        ):
            raise ValueError("SOC and quasi-OCV must be strictly increasing through full charge")
        lo, hi = self.discharge_range_a
        if (
            not 0.3 <= lo < hi <= 3
            or not all(2.4 <= v <= 4.25 for v in self.quasi_ocv_v)
            or not all(0 <= r < 0.3 for r in self.effective_resistance_ohm)
            or max(map(abs, self.ocv_shift_v)) > 0.5
            or max(map(abs, self.resistance_shift_ohm)) > 0.3
        ):
            raise ValueError("invalid discharge calibration range or coefficients")
        return self

    def initial_soc(self, rested_voltage_v: float) -> float:
        if not self.quasi_ocv_v[0] <= rested_voltage_v <= self.quasi_ocv_v[-1] + 0.01:
            raise ValueError("rested voltage outside quasi-OCV support")
        return min(FULL, float(np.interp(rested_voltage_v, self.quasi_ocv_v, self.soc)))


class CalibrationOptions(DomainModel):
    curve: CellCurve
    use_capacity: bool = True
    use_ocv: bool = True
    use_resistance: bool = True
    allow_rate_extrapolation: bool = False


class AppliedCalibration(DomainModel):
    cell_id: NonBlankText
    capacity_ah: float
    initial_soc: float
    final_soc: float
    full_voltage_clamped: bool
    rate_extrapolated: bool


def separate_loads(
    slow_a: np.ndarray, fast_a: np.ndarray, slow_v: np.ndarray, fast_v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Solve V = E + I R pointwise at matched SOC. R includes polarization."""
    if (
        slow_a.ndim != 1
        or not slow_a.size
        or not all(
            x.shape == slow_a.shape and np.isfinite(x).all()
            for x in (slow_a, fast_a, slow_v, fast_v)
        )
        or np.any(slow_a >= 0)
        or np.any(slow_a - fast_a < 0.5)
    ):
        raise ValueError("require aligned, distinct negative load currents")
    resistance = (fast_v - slow_v) / (fast_a - slow_a)
    return slow_v - slow_a * resistance, resistance


def _match(
    trace: Discharge, capacity: float, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    withdrawn = withdrawn_ah(trace.time_s, trace.current_a)
    target = (1 - grid) * capacity
    if withdrawn[-1] < target.max():
        raise ValueError("discharge cannot cover common SOC range")
    n = int(np.searchsorted(withdrawn, target.max())) + 1
    program = ProtocolProgram(
        protocol_id="lg-m50-calibration",
        revision=1,
        time_s=trace.time_s[:n],
        current_a=np.asarray(trace.current_a[:n]) * NOMINAL_AH / capacity,
    )
    reference = Simulator(
        SimulationSpec(experiment=program, initial_soc=FULL),
        temperature_k=trace.temperature_c + 273.15,
    ).solve()
    return tuple(
        np.interp(target, withdrawn[:n], a[:n])
        for a in (trace.current_a, trace.voltage_v, reference.voltage_v)
    )


def calibrate(spec: CalibrationSpec) -> CellCurve:
    slow = spec.slow
    capacity = calculate_cycle_capacity(
        pl.DataFrame({"test_time_second": slow.time_s, "current_ampere": slow.current_a}),
        spec=CapacitySpec(),
    ).discharge_capacity_ah
    if capacity is None or not 4 <= capacity <= 5.5:
        raise ValueError("invalid full-discharge capacity for LG M50")
    grid = np.linspace(0.10, 1.0, spec.grid_points)
    a, v, model_v = _match(slow, capacity, grid)
    b, w, model_w = _match(spec.fast, capacity, grid)
    ocv, resistance = separate_loads(a, b, v, w)
    reference, r0 = separate_loads(a, b, model_v, model_w)
    # Use the measured rested endpoint instead of extrapolating the two loaded starts.
    ocv[-1] = (slow.rested_voltage_v + spec.fast.rested_voltage_v) / 2
    return CellCurve(
        cell_id=spec.cell_id,
        source_sha256=spec.source_sha256,
        capacity_ah=capacity,
        temperature_c=(slow.temperature_c + spec.fast.temperature_c) / 2,
        discharge_range_a=(-np.mean(slow.current_a), -np.mean(spec.fast.current_a)),
        soc=grid,
        quasi_ocv_v=ocv,
        effective_resistance_ohm=resistance,
        ocv_shift_v=ocv - reference,
        resistance_shift_ohm=resistance - r0,
        constant_shift_v=np.mean([v - model_v, w - model_w]),
    )


def calibrated_program(
    program: ProtocolProgram,
    initial_soc: float,
    temperature_c: float,
    options: CalibrationOptions,
    rested_voltage_v: float | None,
) -> tuple[ProtocolProgram, np.ndarray, AppliedCalibration]:
    """Scale equivalent parallel area via current. Keep the original current for voltage shifts."""
    curve = options.curve
    current = np.array(program.current_a)
    capacity = curve.capacity_ah if options.use_capacity else NOMINAL_AH
    soc = initial_soc - withdrawn_ah(program.time_s, program.current_a) / capacity
    lo, hi = curve.discharge_range_a
    outside = bool(np.any(-current < 0.98 * lo) or np.any(-current > 1.02 * hi))
    if outside and not options.allow_rate_extrapolation:
        raise ValueError("current outside fitted rates, explicit extrapolation required")
    if (
        soc.min() < curve.soc[0]
        or abs(curve.temperature_c - temperature_c) > 2
        or np.ptp(current) > 0.03 * abs(np.mean(current))
    ):
        raise ValueError("require supported SOC, temperature and constant discharge")
    shift = np.zeros_like(current)
    if options.use_ocv:
        shift += np.interp(soc, curve.soc, curve.ocv_shift_v)
    if options.use_resistance:
        shift += current * np.interp(soc, curve.soc, curve.resistance_shift_ohm)
    applied = AppliedCalibration(
        cell_id=curve.cell_id,
        capacity_ah=capacity,
        initial_soc=initial_soc,
        final_soc=soc[-1],
        full_voltage_clamped=rested_voltage_v is not None
        and rested_voltage_v > curve.quasi_ocv_v[-1],
        rate_extrapolated=outside,
    )
    return (
        program.model_copy(update={"current_a": tuple(current * NOMINAL_AH / capacity)}),
        shift,
        applied,
    )
