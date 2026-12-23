"""Trajectory-level selection between physics, residual and coupled ensembles."""

from dataclasses import dataclass
from typing import Literal, Self, get_args

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.ml.field_constraints import RADIAL, FieldOptions, Geometry, constrain
from battery.ml.joint_design import SPATIAL, spatial
from battery.ml.solver_checks import OUTPUTS, check_solver
from battery.ml.spme_dynamics import DT, SaltNetwork, rollout
from battery.ml.state_design import FIELDS
from battery.simulation.calibration import (
    AppliedCalibration,
    CalibrationOptions,
    calibrated_program,
)
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.neural import SALT, Network, features
from battery.simulation.parameters import COORDINATES
from battery.simulation.solid import DEVIATIONS
from battery.simulation.solver import Simulator, Trajectory
from battery.simulation.spme_operator import cell

Learned = Literal["corrected", "coupled", "solid"]
Physics = Literal["spme", "dfn"]
Transport = Literal["spme_physics", "spme_data", "spme_hybrid"]
TRANSPORT = get_args(Transport)
Engine = Learned | Physics | Transport
Members = tuple[Network, ...] | tuple[SaltNetwork, ...]
GRID = tuple(range(0, 1201, 15))


class Envelope(DomainModel):
    time_s: tuple[float, ...] = GRID
    initial_soc: tuple[float, float] = (0.30, 0.75)
    temperature_c: tuple[float, float] = (10.0, 40.0)
    rms_current_a: tuple[float, float] = (0.4, 1.1)
    peak_current_a: float = 1.5
    max_abs_log_ratio: float = 0.25
    direction: Literal["charge_or_discharge"] = "charge_or_discharge"


class TransportEnvelope(DomainModel):
    horizon_s: int = 600
    knot_multiple_s: int = DT
    initial_soc: tuple[float, float] = (0.4, 0.7)
    temperature_c: tuple[float, float] = (15.0, 35.0)
    peak_current_a: float = 4.5
    nominal_parameters_only: bool = True
    allows_reversal: bool = True


TRANSPORT_ENVELOPE = TransportEnvelope()
ENVELOPE = Envelope()


class PredictionSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    mode: Engine = Field(
        default="spme", description="Use physics directly or opt into a guarded ensemble."
    )
    fallback: Physics = Field(
        default="spme", description="Physics solver for the entire rejected trajectory."
    )
    time_s: tuple[float, ...] = Field(
        default=GRID,
        min_length=2,
        max_length=512,
        description="Seconds from zero. Default 81 samples every 15 s.",
    )
    current_a: tuple[float, ...] = Field(
        min_length=2,
        max_length=512,
        description="Charging positive amperes at each knot, interpolated linearly.",
    )
    initial_soc: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="Initial SOC fraction. Supply this or a calibrated rested voltage.",
    )
    rested_voltage_v: float | None = Field(
        default=None,
        gt=0,
        lt=6,
        description="Pre-discharge voltage after at least an hour of rest. Requires cell calibration.",
    )
    rest_s: float | None = Field(
        default=None,
        ge=3600,
        description="Duration of the preceding zero-current rest in seconds when using rested_voltage_v.",
    )
    cell_calibration: CalibrationOptions | None = Field(
        default=None,
        description="Optional constant-discharge calibration for nominal Chen2020 SPMe.",
    )
    temperature_c: float = Field(
        default=25,
        ge=-20,
        le=60,
        description="Constant cell and ambient temperature in degrees Celsius.",
    )
    log_ratios: tuple[float, float, float, float] = Field(
        default=(0.0,) * 4,
        description="Natural log ratios to Chen2020 in D_n, D_p, R_n, R_p order.",
    )
    max_spread_mv: float | None = Field(
        default=None,
        ge=0,
        description="Optionally tighten the calibrated RMS disagreement limit in mV.",
    )
    error_budget_mv: float | None = Field(
        default=None, ge=0, description="Reject above this empirical voltage error indicator in mV."
    )
    include_fields: bool = Field(
        default=False,
        description="Include five concentrations on 20 cell centers per region, time first.",
    )

    def program(self) -> ProtocolProgram:
        return ProtocolProgram(
            protocol_id="prediction", revision=1, time_s=self.time_s, current_a=self.current_a
        )

    def starting_soc(self) -> float:
        if self.initial_soc is not None:
            return self.initial_soc
        if self.cell_calibration is None or self.rested_voltage_v is None:
            raise ValueError("rested voltage requires a cell calibration")
        return self.cell_calibration.curve.initial_soc(self.rested_voltage_v)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        self.program()
        if (self.initial_soc is None) == (self.rested_voltage_v is None):
            raise ValueError("supply either initial_soc or rested_voltage_v")
        if (self.rest_s is None) != (self.rested_voltage_v is None):
            raise ValueError("provide rest_s together with rested_voltage_v")
        self.starting_soc()
        if self.cell_calibration and (self.mode != "spme" or any(self.log_ratios)):
            raise ValueError("cell calibration requires nominal spme with zero log ratios")
        if (
            self.time_s[-1] > 86400
            or max(map(abs, self.current_a)) > 25
            or max(map(abs, self.log_ratios)) > 0.5
        ):
            raise ValueError("supported limits are one day, 25 A and absolute log ratio 0.5")
        return self

    def outside(self) -> tuple[str, ...]:
        if self.mode in TRANSPORT:
            domain = TRANSPORT_ENVELOPE
            return tuple(
                name
                for name, invalid in (
                    (
                        "time_grid",
                        self.time_s[-1] > domain.horizon_s
                        or any(t % domain.knot_multiple_s for t in self.time_s),
                    ),
                    (
                        "soc",
                        not domain.initial_soc[0] <= self.starting_soc() <= domain.initial_soc[1],
                    ),
                    (
                        "temperature",
                        not domain.temperature_c[0]
                        <= self.temperature_c
                        <= domain.temperature_c[1],
                    ),
                    ("current", max(map(abs, self.current_a)) > domain.peak_current_a),
                    ("log_ratios", any(self.log_ratios)),
                )
                if invalid
            )
        soc_min, soc_max = ENVELOPE.initial_soc
        temp_min, temp_max = ENVELOPE.temperature_c
        rms_min, rms_max = ENVELOPE.rms_current_a
        return tuple(
            axis
            for axis, invalid in (
                ("time_grid", self.time_s != ENVELOPE.time_s),
                ("soc", not soc_min <= self.starting_soc() <= soc_max),
                ("temperature", not temp_min <= self.temperature_c <= temp_max),
                ("current", max(map(abs, self.current_a)) > ENVELOPE.peak_current_a),
                ("reversal", min(self.current_a) < 0 < max(self.current_a)),
                (
                    "rms_current",
                    not rms_min <= np.sqrt(np.mean(np.square(self.current_a))) <= rms_max,
                ),
                ("log_ratios", max(map(abs, self.log_ratios)) > ENVELOPE.max_abs_log_ratio),
            )
            if invalid
        )


class Calibration(DomainModel):
    count: int = Field(ge=1)
    spread_limit_mv: float = Field(ge=0)
    offset_mv: float = Field(ge=0)


def calibrate(spread_mv: np.ndarray, rmse_mv: np.ndarray) -> Calibration:
    if (
        spread_mv.ndim != 1
        or not spread_mv.size
        or spread_mv.shape != rmse_mv.shape
        or any(not np.isfinite(x).all() or np.any(x < 0) for x in (spread_mv, rmse_mv))
    ):
        raise ValueError("expected aligned finite nonnegative calibration metrics")
    return Calibration(
        count=len(spread_mv),
        spread_limit_mv=np.quantile(spread_mv, 0.9, method="higher"),
        offset_mv=max(0.0, np.quantile(rmse_mv - spread_mv, 0.9, method="higher")),
    )


class Uncertainty(DomainModel):
    spread_mv: float = Field(ge=0)
    spread_limit_mv: float = Field(ge=0)
    error_indicator_mv: float = Field(ge=0)
    calibration_count: int

    def rejections(self, spec: PredictionSpec) -> tuple[str, ...]:
        reasons = []
        if self.spread_mv > self.spread_limit_mv:
            reasons.append("ensemble_spread")
        if spec.error_budget_mv is not None and self.error_indicator_mv > spec.error_budget_mv:
            reasons.append("error_budget")
        return tuple(reasons)


def uncertainty(spec: PredictionSpec, spread_mv: float, calibration: Calibration) -> Uncertainty:
    limit = calibration.spread_limit_mv
    if spec.max_spread_mv is not None:
        limit = min(limit, spec.max_spread_mv)
    return Uncertainty(
        spread_mv=spread_mv,
        spread_limit_mv=limit,
        error_indicator_mv=spread_mv + calibration.offset_mv,
        calibration_count=calibration.count,
    )


@dataclass(frozen=True)
class Estimate:
    voltage_v: np.ndarray
    fields: np.ndarray
    spread_mv: float | None = None
    applied_calibration: AppliedCalibration | None = None


def check_particles(trace: Trajectory, geometry: Geometry) -> None:
    """Check every shell, including the learned deviations omitted from SPMe's total."""
    for i, key in enumerate(DEVIATIONS):
        delta = trace.fields[key]
        actual = trace.fields[RADIAL[i]][:, None, :] + delta
        if (
            np.max(abs(delta.mean(axis=1))) > 1e-6
            or np.any(actual <= 0)
            or np.any(actual >= geometry.maximum_mol_m3[i])
        ):
            raise ValueError("solid inventory or shell concentration check failed")


def _transport(spec: PredictionSpec, members: Members) -> Estimate:
    if spec.outside() or len(members) != 3 or not all(isinstance(m, SaltNetwork) for m in members):
        raise ValueError("expected a supported SPMe profile and three transport networks")
    dense = np.arange(0, spec.time_s[-1] + DT, DT)
    current = np.interp(dense, spec.time_s, spec.current_a)
    model = cell(spec.starting_soc(), spec.temperature_c)
    solid, salt, volts = rollout(model, current, members)
    if np.any((volts < 2.5) | (volts > 4.2)):
        raise ValueError("voltage beyond Chen2020 cutoffs")
    # The pinned particle Galerkin mesh includes the surface as its final node.
    surface = solid[:, [5, 11]] * Geometry.chen().maximum_mol_m3
    fields = np.concatenate(
        (
            np.repeat(surface[:, :, None], 20, axis=2),
            1000 * salt.mean(0).reshape(len(dense), 3, 20),
        ),
        axis=1,
    )
    take = np.asarray(spec.time_s, dtype=int) // DT
    return Estimate(volts.mean(0)[take], fields[take], float(1000 * np.sqrt(np.mean(volts.var(0)))))


def estimate(spec: PredictionSpec, engine: Engine, members: Members = ()) -> Estimate:
    """Compute a candidate without reference labels. Call predict for guarded serving."""
    if engine in TRANSPORT:
        if engine != spec.mode:
            raise ValueError("expected matching transport mode")
        return _transport(spec, members)
    if engine not in ("corrected", "coupled", "solid", "spme", "dfn"):
        raise ValueError("unknown prediction engine")
    learned = engine in ("corrected", "coupled", "solid")
    if learned and (
        len(members) != 3 or any(m.d.size != (101 if engine == "corrected" else 8) for m in members)
    ):
        raise ValueError("expected three members of the selected architecture")
    temp = spec.temperature_c + 273.15
    q = np.array(spec.log_ratios)
    options = FieldOptions(limit_solid=True)
    fields = (*OUTPUTS, *FIELDS, SALT[1], *RADIAL) if engine == "corrected" else OUTPUTS
    if engine == "solid":
        fields = (*OUTPUTS, *RADIAL, *DEVIATIONS)
    initial_soc = spec.starting_soc()
    program = spec.program()
    applied = None
    shift = 0.0
    if spec.cell_calibration:
        if engine != "spme" or any(spec.log_ratios):
            raise ValueError("unsupported calibrated model")
        program, shift, applied = calibrated_program(
            program, initial_soc, spec.temperature_c, spec.cell_calibration, spec.rested_voltage_v
        )
    request = SimulationSpec(
        model=ModelSpec(family="DFN" if engine == "dfn" else "SPMe"),
        experiment=program,
        initial_soc=initial_soc,
        requested_fields=fields,
    )
    traces = []
    for source in members if engine in ("coupled", "solid") else (None,):
        # IDA can fail at a resting DFN initial state followed by a current ramp.
        trace = Simulator(
            request,
            COORDINATES,
            temperature_k=temp,
            neural_source=source,
            solid=engine == "solid",
            initial_step_s=1e-7 if engine == "dfn" else None,
        ).solve(q)
        check_solver(trace, temp, options)
        traces.append(trace)
    low = spatial(traces[0])
    if not learned:
        voltage = traces[0].voltage_v + shift
        if applied and np.any((voltage < 2.5) | (voltage > 4.2)):
            raise ValueError("calibrated voltage outside Chen2020 cutoffs")
        return Estimate(voltage, low, applied_calibration=applied)
    geometry = Geometry.chen()
    if engine == "corrected":
        trace = traces[0]
        x = features(request, trace, q, spec.temperature_c)
        outputs = np.stack([m.predict(x) for m in members])
        volts = trace.voltage_v + outputs[:, :, 0] / 1000
        radial = np.stack([trace.fields[k].T for k in RADIAL], axis=1)
        raw = low + outputs[:, :, 1:].mean(0).reshape(low.shape)
        profiles = constrain(raw, low, radial, geometry, options).concentration_mol_m3
    else:
        if engine == "solid":
            for trace in traces:
                check_particles(trace, geometry)
        volts = np.stack([t.voltage_v for t in traces])
        solved = np.stack([spatial(t) for t in traces])
        if np.any(solved <= 0) or np.any(solved[:, :, :2] >= geometry.maximum_mol_m3[:, None]):
            raise ValueError("invalid coupled concentrations")
        profiles = solved.mean(0)
    if not np.isfinite(volts).all() or np.any((volts < 2.5) | (volts > 4.2)):
        raise ValueError("invalid learned voltage")
    return Estimate(volts.mean(0), profiles, float(1000 * np.sqrt(np.mean(volts.var(0)))))


class Prediction(DomainModel):
    applied_calibration: AppliedCalibration | None = None
    requested: Engine
    used: Engine
    fallback_reasons: tuple[str, ...] = ()
    uncertainty: Uncertainty | None = None
    time_s: tuple[float, ...]
    voltage_v: tuple[float, ...]
    concentrations_mol_m3: dict[str, tuple[tuple[float, ...], ...]] | None = None


def predict(
    spec: PredictionSpec, members: Members = (), calibration: Calibration | None = None
) -> Prediction:
    """Use one engine for all outputs. A failed physics solve propagates to the caller."""
    reasons = ()
    risk = None
    candidate = None
    if spec.mode in ("corrected", "coupled", "solid", *TRANSPORT):
        reasons = tuple(f"outside_{axis}" for axis in spec.outside())
        if not reasons:
            if calibration is None or not members:
                reasons = ("ensemble_unavailable",)
            else:
                try:
                    candidate = estimate(spec, spec.mode, members)
                    risk = uncertainty(spec, candidate.spread_mv, calibration)
                    reasons = risk.rejections(spec)
                except (ValueError, RuntimeError, FloatingPointError):
                    reasons = ("candidate_failed",)
    used = spec.fallback if reasons else spec.mode
    result = estimate(spec, used) if candidate is None or reasons else candidate
    return Prediction(
        requested=spec.mode,
        applied_calibration=result.applied_calibration,
        used=used,
        fallback_reasons=reasons,
        uncertainty=risk,
        time_s=spec.time_s,
        voltage_v=result.voltage_v,
        concentrations_mol_m3={k: result.fields[:, i].tolist() for i, k in enumerate(SPATIAL)}
        if spec.include_fields
        else None,
    )
