"""Frozen-network transfer design. Keep reference labels outside hybrid inference."""

from itertools import product
from time import perf_counter
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.ml.field_constraints import FieldChecks, FieldOptions
from battery.ml.hybrid import OUTPUTS, SolverChecks, check_solver, run_hybrid
from battery.ml.joint_design import joint_recipe, spatial
from battery.ml.joint_network import JointResidual
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator

Direction = Literal["charge", "discharge"]


class Condition(DomainModel):
    soc: float = Field(gt=0, lt=1)
    temperature_c: float = Field(ge=-20, le=60)
    direction: Direction
    amplitude: float = Field(gt=0, le=1)


class TransferStudy(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    options: FieldOptions = FieldOptions()
    seed: int = Field(default=61309, ge=0, strict=True)
    draws: int = Field(default=3, ge=1, le=100, strict=True)
    profiles: tuple[Literal["stairs", "chirp"], ...] = ("stairs", "chirp")
    soc: tuple[float, ...] = (0.75,)
    temperature_c: tuple[float, ...] = (25.0,)
    directions: tuple[Direction, ...] = ("discharge",)
    amplitude: float = Field(default=1, gt=0, le=1)
    include_reference: bool = False
    improvement: float = Field(default=0.1, gt=0, lt=1)

    def conditions(self) -> tuple[Condition, ...]:
        grid = [
            Condition(soc=s, temperature_c=t, direction=d, amplitude=self.amplitude)
            for s, t, d in product(self.soc, self.temperature_c, self.directions)
        ]
        if self.include_reference:
            grid.insert(
                0, Condition(soc=0.75, temperature_c=25, direction="discharge", amplitude=1)
            )
        return tuple(grid)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if any(
            not axis or len(set(axis)) != len(axis)
            for axis in (self.soc, self.temperature_c, self.directions, self.profiles)
        ):
            raise ValueError("require nonempty unique axes")
        grid = self.conditions()
        if len(set(grid)) != len(grid):
            raise ValueError("duplicate reference")
        if not self.options.allow_transfer and any(
            c.soc != 0.75 or c.temperature_c != 25 or c.direction == "charge" for c in grid
        ):
            raise ValueError("set allow_transfer for untrained conditions")
        return self

    def parameters(self) -> np.ndarray:
        return np.random.default_rng(self.seed).uniform(-0.25, 0.25, (self.draws, 4))


def protocol(condition: Condition, profile: str) -> SimulationSpec:
    base = joint_recipe((profile, 0)).experiment
    sign = 1 if condition.direction == "charge" else -1
    program = ProtocolProgram(
        protocol_id=f"{profile}-{condition.direction}-{condition.amplitude:g}",
        revision=1,
        time_s=base.time_s,
        current_a=sign * condition.amplitude * np.abs(base.current_a),
    )
    return SimulationSpec(initial_soc=condition.soc, experiment=program)


class TransferRow(DomainModel):
    condition: Condition
    profile: str
    draw: int
    q: tuple[float, ...]
    transfer_axes: tuple[str, ...]
    limited_positions: int
    before: FieldChecks
    after: FieldChecks
    checks: dict[str, SolverChecks]
    voltage_rmse_mv: dict[str, float]
    field_rmse_mol_m3: dict[str, tuple[float, ...]]
    elapsed_s: dict[str, float]


def evaluate(
    study: TransferStudy,
    condition: Condition,
    profile: str,
    draw: int,
    ensemble: tuple[JointResidual, ...],
) -> TransferRow:
    if (
        condition not in study.conditions()
        or profile not in study.profiles
        or not 0 <= draw < study.draws
    ):
        raise ValueError("unexpected transfer case")
    spec = protocol(condition, profile)
    q = study.parameters()[draw]
    kelvin = condition.temperature_c + 273.15
    result = run_hybrid(spec, q, ensemble, study.options, temperature_k=kelvin)
    start = perf_counter()
    reference = spec.model_copy(
        update={"model": ModelSpec(family="DFN"), "requested_fields": OUTPUTS}
    )
    truth = Simulator(reference, COORDINATES, temperature_k=kelvin).solve(q)
    checks = check_solver(truth, kelvin, study.options)
    target = spatial(truth)
    return TransferRow(
        condition=condition,
        profile=profile,
        draw=draw,
        q=q,
        transfer_axes=result.transfer_axes,
        limited_positions=result.constraints.limited_positions,
        before=result.constraints.before,
        after=result.constraints.after,
        checks={**result.solver_checks, "DFN": checks},
        elapsed_s={**result.elapsed_s, "DFN": perf_counter() - start},
        voltage_rmse_mv={
            k: 1000 * np.mean((v - truth.voltage_v) ** 2) ** 0.5
            for k, v in result.voltage_v.items()
        },
        field_rmse_mol_m3={
            k: np.mean((v - target) ** 2, axis=(0, 2)) ** 0.5
            for k, v in result.fields_mol_m3.items()
        },
    )


class TransferScore(DomainModel):
    condition: Condition
    count: int
    median_voltage_mv: dict[str, float]
    median_fields_mol_m3: dict[str, tuple[float, ...]]
    projected_pass: bool
    feedback_electrolyte_pass: bool | None
    feedback_voltage_pass: bool | None


def summarize(study: TransferStudy, rows: list[TransferRow]) -> list[TransferScore]:
    expected = set(product(study.conditions(), study.profiles, range(study.draws)))
    if len(rows) != len(expected) or {(r.condition, r.profile, r.draw) for r in rows} != expected:
        raise ValueError("missing or duplicated comparison")
    results = []
    for c in study.conditions():
        group = [r for r in rows if r.condition == c]
        v = {k: np.median([r.voltage_rmse_mv[k] for r in group]) for k in group[0].voltage_rmse_mv}
        f = {
            k: np.median([r.field_rmse_mol_m3[k] for r in group], axis=0)
            for k in group[0].field_rmse_mol_m3
        }
        limit = f["SPMe"] * (1 - study.improvement)
        feedback = study.options.feedback_tau_s is not None
        results.append(
            TransferScore(
                condition=c,
                count=len(group),
                median_voltage_mv=v,
                median_fields_mol_m3=f,
                projected_pass=bool(np.all((f["SPMe"] > 0) & (f["projected"] <= limit))),
                feedback_electrolyte_pass=bool(np.all(f["feedback"][2:] <= limit[2:]))
                if feedback
                else None,
                feedback_voltage_pass=bool(v["feedback"] <= (1 - study.improvement) * v["SPMe"])
                if feedback
                else None,
            )
        )
    return results
