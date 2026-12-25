"""Causal voltage residuals learned from two rested LG M50 discharge starts."""

from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.protocol import ProtocolProgram
from battery.ml.replay import VoltageSamples
from battery.simulation.calibration import FULL, CalibrationSpec, Discharge
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator

HORIZON_S = 1200


class DynamicsSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    time_constants_s: tuple[float, float, float] = (10, 60, 300)
    ridge_a2: float = Field(default=0.001, gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        a, b, c = self.time_constants_s
        if not 0 < a < b < c <= HORIZON_S:
            raise ValueError("require ordered positive time constants within the horizon")
        return self


DEFAULT_SPEC = DynamicsSpec()


class Drive(DomainModel):
    """Only exogenous inputs and initial conditions. No target voltage is required."""

    program: ProtocolProgram
    family: Literal["LG_M50", "FZJ_INR21700"]
    temperature_c: float = Field(ge=20, le=30)
    initial_soc: float = Field(gt=0, lt=1)
    preceding_rest_s: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.program.time_s[-1] > HORIZON_S or max(map(abs, self.program.current_a)) > 3:
            raise ValueError("dynamic discharge study supports at most 1200 seconds and 3 A")
        return self

    def outside(self) -> tuple[str, ...]:
        current = np.asarray(self.program.current_a)
        return tuple(
            reason
            for reason, failed in (
                ("cell_family", self.family != "LG_M50"),
                ("initial_soc", self.initial_soc != FULL),
                ("rest", self.preceding_rest_s is None or self.preceding_rest_s < 3600),
                ("temperature", not 25 <= self.temperature_c <= 29),
                ("duration", self.program.time_s[-1] < 60),
                ("sampling", np.max(np.diff(self.program.time_s)) > 60),
                (
                    "load",
                    np.ptp(current) > 0.03 * abs(np.mean(current))
                    or not any(np.all(abs(current + i) <= 0.03 * i) for i in (0.5, 2.5)),
                ),
            )
            if failed
        )


class DynamicsCurve(DomainModel):
    spec: DynamicsSpec
    cell_id: NonBlankText
    source_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    static_mohm: tuple[float, float]
    dynamic_mohm: tuple[float, ...] = Field(min_length=8, max_length=8)

    def check_holdout(self, cell_id: str, source_sha256: str) -> None:
        if cell_id.strip().casefold() == self.cell_id.strip().casefold() or (
            source_sha256.strip().lower() == self.source_sha256
        ):
            raise ValueError("training cell or source reused as a holdout")


class DynamicsPrediction(DomainModel):
    time_s: tuple[float, ...]
    spme_v: tuple[float, ...]
    static_v: tuple[float, ...]
    dynamic_v: tuple[float, ...]
    extrapolation: tuple[str, ...]


def start(trace: Discharge) -> tuple[Drive, VoltageSamples]:
    """Keep every original knot through 1200 s after the first loaded sample."""
    n = int(np.searchsorted(trace.time_s, HORIZON_S, side="right"))
    if trace.time_s[-1] < HORIZON_S or n < 8:
        raise ValueError("insufficient observations for a discharge start")
    program = ProtocolProgram(
        protocol_id="lg-m50-start",
        revision=1,
        time_s=trace.time_s[:n],
        current_a=trace.current_a[:n],
    )
    drive = Drive(
        program=program,
        family="LG_M50",
        temperature_c=trace.temperature_c,
        initial_soc=FULL,
        preceding_rest_s=trace.rest_s,
    )
    return drive, VoltageSamples(time_s=program.time_s, voltage_v=trace.voltage_v[:n])


def features(program: ProtocolProgram, spec: DynamicsSpec) -> np.ndarray:
    """Return eight causal current features in A, including a static two-column prefix."""
    times, current = np.asarray(program.time_s), np.asarray(program.current_a)
    tau = np.asarray(spec.time_constants_s)
    states = np.zeros((len(times), 4))
    states[:, 0] = current
    # Exact update for tau * du/dt = I - u under linear interpolation between knots.
    for j, dt in enumerate(np.diff(times), start=1):
        decay = np.exp(-dt / tau)
        mean = -np.expm1(-dt / tau) * tau / dt
        states[j, 1:] = (
            decay * states[j - 1, 1:] + (mean - decay) * current[j - 1] + (1 - mean) * current[j]
        )
    # Add an odd, load-dependent term per channel. The divisor is the higher training load.
    return np.stack([states, states * abs(states) / 2.5], axis=-1).reshape(len(times), 8)


def _physics(drive: Drive) -> np.ndarray:
    spec = SimulationSpec(experiment=drive.program, initial_soc=drive.initial_soc)
    return Simulator(spec, temperature_k=drive.temperature_c + 273.15).solve().voltage_v


def fit(train: CalibrationSpec, spec: DynamicsSpec = DEFAULT_SPEC) -> DynamicsCurve:
    """Ridge regression on voltage residuals in mV, weighting each discharge equally."""
    blocks = []
    targets = []
    for trace in (train.slow, train.fast):
        drive, observed = start(trace)
        if drive.outside():
            raise ValueError("require supported LG M50 discharge conditions for fitting")
        scale = np.sqrt(len(observed.time_s))
        blocks.append(features(drive.program, spec) / scale)
        targets.append(1000 * (np.asarray(observed.voltage_v) - _physics(drive)) / scale)

    def solve(size: int) -> np.ndarray:
        design = np.vstack([np.vstack(blocks)[:, :size], np.sqrt(spec.ridge_a2) * np.eye(size)])
        target = np.concatenate([*targets, np.zeros(size)])
        return np.linalg.lstsq(design, target, rcond=None)[0]

    return DynamicsCurve(
        spec=spec,
        cell_id=train.cell_id,
        source_sha256=train.source_sha256,
        static_mohm=solve(2),
        dynamic_mohm=solve(8),
    )


def predict(
    curve: DynamicsCurve, drive: Drive, *, allow_extrapolation: bool = False
) -> DynamicsPrediction:
    """Use a single SPMe solve for all comparisons. Corrections affect only the readout."""
    outside = drive.outside()
    if outside and not allow_extrapolation:
        raise ValueError(f"outside calibrated conditions: {outside}")
    raw = _physics(drive)
    x = features(drive.program, curve.spec)
    return DynamicsPrediction(
        time_s=drive.program.time_s,
        spme_v=raw,
        static_v=raw + x[:, :2] @ curve.static_mohm / 1000,
        dynamic_v=raw + x @ curve.dynamic_mohm / 1000,
        extrapolation=outside,
    )
