"""Synthetic SPMe transfer benchmark. Test rows never enter preprocessing or training."""

from itertools import product
from time import perf_counter
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.ml.datasets import Family, SplitSpec, Trajectories
from battery.ml.neural_operators import NeuralOperatorSpec
from battery.ml.training import TrainingSpec
from battery.simulation.inference import ParameterFitResult, ParameterFitSpec, fit_parameters
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import SensitivityResult, check_derivatives, screen
from battery.simulation.solver import Simulator


class PilotSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    seed: int = Field(default=183, ge=0, strict=True)
    train_count: int = Field(default=64, ge=4, strict=True)
    test_count: int = Field(default=6, ge=1, strict=True)
    epochs: int = Field(default=500, ge=1, strict=True)
    target_improvement: float = Field(default=0.10, gt=0, lt=1)
    jacobian_weight: float = Field(default=0.1, gt=0)
    fit: ParameterFitSpec = ParameterFitSpec(starts=((0.0,) * 4, (-0.15, 0.15, -0.15, 0.15)))

    @model_validator(mode="after")
    def _pilot_bounds(self) -> Self:
        if (
            len(self.fit.starts[0]) != len(COORDINATES)
            or len(set(self.fit.starts)) < 2
            or self.fit.log_bound <= 0.1
        ):
            raise ValueError(
                "pilot needs distinct four-coordinate starts and bounds containing the direct check"
            )
        return self

    def training(self, split: SplitSpec, sensors: int) -> tuple[TrainingSpec, TrainingSpec]:
        model = NeuralOperatorSpec(sensors=sensors, coordinates=len(COORDINATES))
        baseline = TrainingSpec(seed=split.seed, model=model, epochs=self.epochs)
        return baseline, baseline.model_copy(update={"jacobian_weight": self.jacobian_weight})


def protocol(family: Family, factor: float = 1.0) -> SimulationSpec:
    t = np.linspace(0.0, 1200.0, 81)
    if family == "pulse":
        discharge = np.where(t % 400 < 225, 5.75, 0.0)
    elif family == "wave":
        discharge = 2.7 + 2.6 * np.sin(2 * np.pi * t / 400)
    else:
        raise ValueError("unknown protocol family")
    return SimulationSpec(
        experiment=ProtocolProgram(
            protocol_id=f"{family}-{factor:g}", revision=1, time_s=t, current_a=-factor * discharge
        )
    )


class ScreenReport(DomainModel):
    simulation: SimulationSpec
    points: tuple[tuple[float, ...], ...]
    screens: tuple[SensitivityResult, ...]
    derivative_errors: tuple[float, ...]
    direct_truth: tuple[float, ...]
    direct: ParameterFitResult
    eligible: bool


def screen_protocol(sim: Simulator, spec: PilotSpec) -> ScreenReport:
    """Require local resolution at center and all corners plus a direct inverse sanity check."""
    fit = spec.fit
    n = len(sim.coordinates)
    points = ((0.0,) * n, *product((-fit.log_bound, fit.log_bound), repeat=n))
    screens = tuple(screen(sim.response(np.asarray(q))[1], fit.sensitivity) for q in points)
    errors = check_derivatives(sim, np.zeros(n), fit.sensitivity)
    truth = np.array([0.1, -0.1, 0.1, -0.1])
    direct = fit_parameters(sim.response, sim.solve(truth).voltage_v, sim.reference, fit)
    eligible = (
        not any(s.diagnostics for s in screens)
        and max(errors) <= fit.sensitivity.max_relative_error
        and all(
            a.failure is None and np.max(np.abs(a.solution - truth)) < 0.01 for a in direct.attempts
        )
    )
    return ScreenReport(
        simulation=sim.spec,
        points=points,
        screens=screens,
        derivative_errors=errors,
        direct_truth=truth,
        direct=direct,
        eligible=eligible,
    )


class GenerationCost(DomainModel):
    forward_s: float
    derivative_s: float
    paired_count: int
    total_s: float


def generate(
    train_family: Family, held_out: Simulator, spec: PilotSpec
) -> tuple[Trajectories, SplitSpec, tuple[SimulationSpec, ...], GenerationCost]:
    start = perf_counter()
    train = tuple(
        Simulator(protocol(train_family, f), COORDINATES) for f in (0.75, 0.85, 0.95, 1.05)
    )
    programs = (*train, held_out)
    if any(
        s.coordinates != held_out.coordinates
        or s.reference != held_out.reference
        or not np.array_equal(s.time_s, held_out.time_s)
        for s in train
    ):
        raise ValueError("coordinate references and sensor grids must agree")
    rng = np.random.default_rng(spec.seed)
    count = spec.train_count + spec.test_count
    split = SplitSpec(
        seed=spec.seed,
        train=tuple(range(spec.train_count)),
        test=tuple(range(spec.train_count, count)),
    )
    q = rng.uniform(-spec.fit.log_bound, spec.fit.log_bound, (count, len(COORDINATES)))
    current = []
    voltage = []
    jac = []
    indices = []
    forward_s = derivative_s = 0.0
    for i, draw in enumerate(q):
        idx = i % len(train) if i < spec.train_count else len(train)
        sim = programs[idx]
        # Time the same four warm draws with and without sensitivities.
        if i < len(train):
            sim.solve(draw)
            timer = perf_counter()
            sim.solve(draw)
            forward_s += perf_counter() - timer
            sim.response(draw)
        timer = perf_counter()
        v, j = sim.response(draw)
        if i < len(train):
            derivative_s += perf_counter() - timer
        voltage.append(v)
        jac.append(j)
        current.append(sim.spec.experiment.current_a)
        indices.append(idx)
    data = Trajectories(
        held_out.time_s, np.array(current), q, np.array(voltage), np.array(jac), np.array(indices)
    )
    data.validate_split(split)
    return (
        data,
        split,
        tuple(s.spec for s in programs),
        GenerationCost(
            forward_s=forward_s,
            derivative_s=derivative_s,
            paired_count=len(train),
            total_s=perf_counter() - start,
        ),
    )


class Recovery(DomainModel):
    row: int
    noise_sd_v: float
    truth: tuple[float, ...]
    fits: dict[str, ParameterFitResult]

    def errors(self, method: str) -> tuple[float, ...] | None:
        fit = self.fits[method]
        if not fit.estimates:
            return None
        return tuple(abs(e.log_ratio - q) for e, q in zip(fit.estimates, self.truth, strict=True))


class Comparison(DomainModel):
    median_absolute_log_error: dict[str, float]
    failed_fits: dict[str, int]
    failed_starts: dict[str, int]
    bound_hits: dict[str, int]
    paired_rows: int
    passed: bool


def compare(rows: tuple[Recovery, ...], spec: PilotSpec) -> Comparison:
    methods = ("A", "B", "SPMe")
    failures = {m: sum(not row.fits[m].estimates for row in rows) for m in methods}
    failed_starts = {
        m: sum(a.failure is not None for row in rows for a in row.fits[m].attempts) for m in methods
    }
    pairs = [r for r in rows if all(r.fits[m].estimates for m in methods)]
    medians = {m: float(np.median([r.errors(m) for r in pairs])) for m in methods} if pairs else {}
    passed = bool(
        pairs
        and medians["A"] > 0
        and medians["B"] <= (1 - spec.target_improvement) * medians["A"]
        and failures["B"] <= failures["A"]
        and failed_starts["B"] <= failed_starts["A"]
    )
    return Comparison(
        median_absolute_log_error=medians,
        failed_fits=failures,
        failed_starts=failed_starts,
        bound_hits={
            m: sum(any(w.code == "at_bound" for w in row.fits[m].diagnostics) for row in rows)
            for m in methods
        },
        paired_rows=len(pairs),
        passed=passed,
    )
