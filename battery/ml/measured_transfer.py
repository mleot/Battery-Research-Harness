"""Voltage-only transfer on a discharge and relaxation window at nominal Chen2020."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pybamm

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.ml.field_constraints import FieldOptions
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator

if TYPE_CHECKING:
    from battery.ml.joint_network import JointResidual


class MeasuredScore(DomainModel):
    start_row: int
    inferred_initial_soc: float
    raw_in_bounds: bool
    limited_positions: int
    scored_samples: int
    rmse_mv: dict[str, float]
    elapsed_s: dict[str, float]


def measured_recipe(
    time_s: np.ndarray, current_a: np.ndarray, initial_v: float, release: int
) -> SimulationSpec:
    if (
        time_s.ndim != 1
        or current_a.shape != time_s.shape
        or not 2 <= release < len(time_s)
        or not np.isfinite(time_s).all()
        or not np.isfinite(current_a).all()
        or time_s[0] != 0
        or time_s[-1] < 1200
        or np.any(np.diff(time_s) <= 0)
        or np.max(np.diff(time_s)) > 1.1
        or current_a[0] != 0
        or np.any(current_a[1:release] >= 0)
        or np.max(abs(current_a[release:])) > 0.01
        or not 0 < time_s[release] < 1200
    ):
        raise ValueError("require aligned discharge then rest covering 1200 s")
    values = pybamm.ParameterValues("Chen2020")
    x0, x1, _, _ = pybamm.lithium_ion.get_min_max_stoichiometries(values)
    x, _ = pybamm.lithium_ion.get_initial_stoichiometries(f"{float(initial_v)} V", values)
    soc = float((x - x0) / (x1 - x0))
    # Preserve both measured step edges. Score only the regular 15 s grid.
    knots = np.unique(np.r_[np.arange(0, 1201, 15), time_s[[1, release - 1, release]]])
    return SimulationSpec(
        initial_soc=soc,
        experiment=ProtocolProgram(
            protocol_id="fzj-step-29",
            revision=1,
            time_s=knots,
            current_a=np.interp(knots, time_s, current_a),
        ),
    )


def evaluate_window(
    start: int,
    time_s: np.ndarray,
    current_a: np.ndarray,
    voltage_v: np.ndarray,
    release: int,
    ensemble: tuple[JointResidual, ...],
    options: FieldOptions,
) -> MeasuredScore:
    if voltage_v.shape != time_s.shape or not len(time_s) or not np.isfinite(voltage_v).all():
        raise ValueError("require aligned finite voltage")
    spec = measured_recipe(time_s, current_a, voltage_v[0], release)
    q = np.zeros(4)
    from battery.ml.hybrid import run_hybrid

    result = run_hybrid(spec, q, ensemble, options)
    begin = perf_counter()
    # Start below the sub-second measured current ramp without relaxing tolerances.
    dfn = Simulator(
        spec.model_copy(update={"model": ModelSpec(family="DFN")}), COORDINATES, initial_step_s=1e-8
    ).solve(q)
    elapsed = perf_counter() - begin
    sample = np.arange(15, 1201, 15)
    observed = np.interp(sample, time_s, voltage_v)
    idx = np.searchsorted(spec.experiment.time_s, sample)
    predicted = {**result.voltage_v, "DFN": dfn.voltage_v}
    return MeasuredScore(
        start_row=start,
        inferred_initial_soc=spec.initial_soc,
        raw_in_bounds=result.constraints.before.in_bounds,
        limited_positions=result.constraints.limited_positions,
        scored_samples=len(sample),
        rmse_mv={k: 1000 * np.mean((v[idx] - observed) ** 2) ** 0.5 for k, v in predicted.items()},
        elapsed_s={**result.elapsed_s, "DFN": elapsed},
    )
