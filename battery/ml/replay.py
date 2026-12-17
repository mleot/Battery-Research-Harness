"""Voltage scoring on measured samples with a separately specified simulation grid."""

from typing import Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.ml.adaptive import GRID, PredictionSpec
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator


class VoltageSamples(DomainModel):
    time_s: tuple[float, ...] = Field(min_length=2, max_length=4096)
    voltage_v: tuple[float, ...]

    @model_validator(mode="after")
    def validate_samples(self) -> Self:
        if (
            len(self.time_s) != len(self.voltage_v)
            or self.time_s[0] < 0
            or np.any(np.diff(self.time_s) <= 0)
            or not all(0 < v < 6 for v in self.voltage_v)
        ):
            raise ValueError(
                "expected ordered nonnegative sample times and aligned cell voltages in V"
            )
        return self


class VoltageScore(DomainModel):
    count: int = Field(ge=2)
    rmse_mv: float = Field(ge=0)
    bias_mv: float
    max_absolute_mv: float = Field(ge=0)

    @model_validator(mode="after")
    def check_metrics(self) -> Self:
        if abs(self.bias_mv) > self.rmse_mv + 1e-9 or self.rmse_mv > self.max_absolute_mv + 1e-9:
            raise ValueError("inconsistent bias, RMSE and peak error")
        return self


def score_voltage(
    samples: VoltageSamples, time_s: tuple[float, ...], voltage_v: tuple[float, ...]
) -> VoltageScore:
    if (
        len(time_s) != len(voltage_v)
        or len(time_s) < 2
        or not np.isfinite([time_s, voltage_v]).all()
        or np.any(np.diff(time_s) <= 0)
        or samples.time_s[0] < time_s[0]
        or samples.time_s[-1] > time_s[-1]
    ):
        raise ValueError("samples must be covered by the finite prediction grid")
    errors = 1000 * (np.interp(samples.time_s, time_s, voltage_v) - samples.voltage_v)
    return VoltageScore(
        count=len(errors),
        rmse_mv=np.sqrt(np.mean(errors**2)),
        bias_mv=np.mean(errors),
        max_absolute_mv=np.max(abs(errors)),
    )


def discharge_windows(
    time_s: np.ndarray,
    current_a: np.ndarray,
    voltage_v: np.ndarray,
    ambient_c: np.ndarray,
    starts_s: tuple[int, ...],
    capacity_ah: float,
) -> list[tuple[PredictionSpec, VoltageSamples]]:
    """Count charge from the start of a full discharge. No voltage-based alignment."""
    if (
        time_s.ndim != 1
        or len(time_s) < 2
        or any(
            a.shape != time_s.shape or not np.isfinite(a).all()
            for a in (time_s, current_a, voltage_v, ambient_c)
        )
        or time_s[0] != 0
        or np.any(np.diff(time_s) <= 0)
        or np.max(np.diff(time_s)) > 30.1
        or np.any(current_a >= 0)
        or not np.isfinite(capacity_ah)
        or capacity_ah <= 0
    ):
        raise ValueError(
            "expected a continuous signed discharge from zero time and positive capacity"
        )
    result = []
    for start in starts_s:
        if start < 0 or start + GRID[-1] > time_s[-1]:
            raise ValueError("window extends outside discharge")
        history = np.append(time_s[time_s < start], start)
        amps = np.interp(history, time_s, current_a)
        charge_ah = np.sum((amps[1:] + amps[:-1]) * np.diff(history)) / 7200
        profile = PredictionSpec(
            initial_soc=1 + charge_ah / capacity_ah,
            temperature_c=np.interp(start, time_s, ambient_c),
            current_a=np.interp(start + np.asarray(GRID), time_s, current_a),
        )
        mask = (time_s > start) & (time_s <= start + GRID[-1])
        result.append(
            (profile, VoltageSamples(time_s=time_s[mask] - start, voltage_v=voltage_v[mask]))
        )
    return result


def continuous_discharge(
    time_s: np.ndarray, current_a: np.ndarray, temperature_c: float
) -> tuple[float, ...]:
    """Run the full current history from a nearly full state without window resets."""
    program = ProtocolProgram(
        protocol_id="continuous-discharge", revision=1, time_s=time_s, current_a=current_a
    )
    if max(program.current_a) >= 0:
        raise ValueError("expected a continuous discharge")
    spec = SimulationSpec(experiment=program, initial_soc=0.999999)
    return tuple(Simulator(spec, temperature_k=temperature_c + 273.15).solve().voltage_v)


def adjusted_rmse_mv(score: VoltageScore, offset_mv: float) -> float:
    """RMSE after subtracting a fixed bias estimated on separate observations."""
    if not np.isfinite(offset_mv):
        raise ValueError("expected a finite voltage offset")
    return float(np.sqrt(max(0, score.rmse_mv**2 - 2 * offset_mv * score.bias_mv + offset_mv**2)))
