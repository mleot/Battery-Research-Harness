"""Measured M50LT drive starts. Calibrate one cell and predict unseen cells and profiles."""

from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.protocol import ProtocolProgram
from battery.domain.provenance import SHA256Hex
from battery.ml.measured_dynamics import DEFAULT_SPEC, DynamicsSpec, features
from battery.ml.replay import VoltageSamples
from battery.simulation.calibration import FULL
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator

HORIZON_S = 300
INITIAL_STEP_S = 1e-7
Cell = Literal["NMC063", "NMC068", "NMC069"]


class DriveStart(DomainModel):
    """The first five minutes of motion after a near-full, rested start."""

    cell: Cell
    family: Literal["LG_M50LT"]
    ambient_c: Literal[25]
    preceding_rest_s: Literal[7200]
    source_sha256: SHA256Hex
    program: ProtocolProgram

    @model_validator(mode="after")
    def _valid_motion(self) -> Self:
        t, i = self.program.time_s, self.program.current_a
        if not HORIZON_S - 0.11 <= t[-1] <= HORIZON_S or len(t) > 4096 or max(np.diff(t)) > 0.11:
            raise ValueError("require native drive samples covering 300 s without gaps")
        if abs(i[0]) > 0.1 or i[1] >= -0.1 or min(i) < -10 or max(i) > 0.01:
            raise ValueError("expected discharge onset, no regeneration and at most 10 A")
        return self


class DriveMeasurement(DomainModel):
    drive: DriveStart
    observed: VoltageSamples

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        if self.drive.program.time_s != self.observed.time_s:
            raise ValueError("voltage and current grids must match")
        return self


class DriveCalibration(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    spec: DynamicsSpec
    cell: Cell
    profiles: tuple[NonBlankText, ...] = Field(min_length=4, max_length=4)
    sources: tuple[SHA256Hex, ...] = Field(min_length=4, max_length=4)
    peak_a: float = Field(gt=0.1, le=10)
    bias_only_mv: float
    static_offset_mv: float
    static_mohm: tuple[float, float]
    dynamic_offset_mv: float
    dynamic_mohm: tuple[float, ...] = Field(min_length=8, max_length=8)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len(set(self.profiles)) != 4 or len(set(self.sources)) != 4:
            raise ValueError("require four distinct training profiles and sources")
        return self


class DrivePrediction(DomainModel):
    time_s: tuple[float, ...]
    spme_v: tuple[float, ...]
    bias_only_v: tuple[float, ...]
    static_v: tuple[float, ...]
    dynamic_v: tuple[float, ...]
    above_training_peak: bool


def _nominal(drive: DriveStart) -> np.ndarray:
    spec = SimulationSpec(experiment=drive.program, initial_soc=FULL)
    # Native cycler knots can be milliseconds apart at command changes.
    return (
        Simulator(spec, temperature_k=drive.ambient_c + 273.15, initial_step_s=INITIAL_STEP_S)
        .solve()
        .voltage_v
    )


def fit_drives(
    training: tuple[DriveMeasurement, ...], spec: DynamicsSpec = DEFAULT_SPEC
) -> DriveCalibration:
    """Equal weight per drive, unpenalized intercept, ridge on the current features."""
    if len(training) != 4 or len({r.drive.cell for r in training}) != 1:
        raise ValueError("train on four profiles of a single cell")
    profiles = tuple(r.drive.program.protocol_id for r in training)
    sources = tuple(r.drive.source_sha256 for r in training)
    if len(set(profiles)) != 4 or len(set(sources)) != 4:
        raise ValueError("duplicate training profile or source")
    x, y = [], []
    for row in training:
        design = features(row.drive.program, spec)
        scale = np.sqrt(len(design))
        x.append(np.column_stack((np.ones(len(design)), design)) / scale)
        y.append(1000 * (np.asarray(row.observed.voltage_v) - _nominal(row.drive)) / scale)

    def fit_columns(count: int) -> np.ndarray:
        penalty = np.sqrt(spec.ridge_a2) * np.eye(count)[1:]
        return np.linalg.lstsq(
            np.vstack([np.vstack(x)[:, :count], penalty]),
            np.concatenate([*y, np.zeros(count - 1)]),
            rcond=None,
        )[0]

    static = fit_columns(3)
    dynamic = fit_columns(9)
    return DriveCalibration(
        spec=spec,
        cell=training[0].drive.cell,
        profiles=profiles,
        sources=sources,
        peak_a=max(-min(r.drive.program.current_a) for r in training),
        bias_only_mv=fit_columns(1)[0],
        static_offset_mv=static[0],
        static_mohm=static[1:],
        dynamic_offset_mv=dynamic[0],
        dynamic_mohm=dynamic[1:],
    )


def predict_holdout(
    fitted: DriveCalibration, drive: DriveStart, *, allow_peak_extrapolation: bool = False
) -> DrivePrediction:
    """Freeze all coefficients. No initial voltage or voltage labels enter this calculation."""
    if (
        drive.cell == fitted.cell
        or drive.program.protocol_id in fitted.profiles
        or drive.source_sha256 in fitted.sources
    ):
        raise ValueError("training cell, profile or source reused as a holdout")
    above = -min(drive.program.current_a) > fitted.peak_a
    if above and not allow_peak_extrapolation:
        raise ValueError("exceeds training peak current")
    raw = _nominal(drive)
    x = features(drive.program, fitted.spec)
    return DrivePrediction(
        time_s=drive.program.time_s,
        spme_v=raw,
        bias_only_v=raw + fitted.bias_only_mv / 1000,
        static_v=raw + (fitted.static_offset_mv + x[:, :2] @ fitted.static_mohm) / 1000,
        dynamic_v=raw + (fitted.dynamic_offset_mv + x @ fitted.dynamic_mohm) / 1000,
        above_training_peak=above,
    )
