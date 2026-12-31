"""Repeated, charge-balanced sine cycles with solvent-limited SEI growth (pilot v1)."""

from dataclasses import dataclass, replace

import numpy as np
import pybamm
from pydantic import Field

from battery.domain.base import DomainModel

_PERIOD = 3600
_D = "SEI solvent diffusivity [m2.s-1]"
_SEI = "Negative SEI concentration [mol.m-3]"
_NEG = "X-averaged negative particle concentration [mol.m-3]"


class Cycling(DomainModel):
    peak_a: float = Field(ge=1, le=4)
    diffusivity_m2_s: float = Field(ge=1e-20, le=3e-19)
    cycles: int = Field(default=20, ge=2, le=100)
    stride: int = Field(default=1, ge=1, le=10)
    max_sei_fraction: float = Field(default=1.0, gt=0, le=1)


@dataclass(frozen=True)
class AgingTrace:
    anchors: tuple[int, ...]
    voltage_v: np.ndarray
    loss_mol: np.ndarray
    inventory_error_mol: float
    fallbacks: int


class CycleSolver:
    """Reuse one discretization for serial calls. Each run restarts at 60% SOC."""

    def __init__(self):
        values = pybamm.ParameterValues("OKane2022")
        # Solver states use zero references and dimensionless concentrations.
        # Convert the SEI increment to an equal inventory loss in negative particles.
        self._ratio = (
            values["Ratio of lithium moles to SEI moles"]
            / values["Negative electrode active material volume fraction"]
        )
        current = pybamm.InputParameter("peak") * pybamm.sin(2 * np.pi * pybamm.t / _PERIOD)
        values.update({_D: "[input]", "Current function [A]": current})
        model = pybamm.lithium_ion.SPMe({"SEI": "solvent-diffusion limited"})
        sim = pybamm.Simulation(
            model, parameter_values=values, solver=pybamm.IDAKLUSolver(atol=1e-9, rtol=1e-8)
        )
        sim.build(initial_soc=0.6, inputs={_D: 1e-19, "peak": 2.0})
        self._model = sim.built_model
        self._solver = sim.solver
        states = {x.name: x for x in self._model.rhs}
        self._ratio *= float(states[_SEI].scale.evaluate()) / float(states[_NEG].scale.evaluate())
        self._slices = {name: self._model.y_slices[x][0] for name, x in states.items()}

    def _jump(self, anchor: pybamm.Solution, count: int, limit: float) -> pybamm.Solution | None:
        # L dL/dt = constant here. Estimate growth of L² from the last full cycle.
        states = anchor.all_ys[-1]
        y = states[:, -1:].copy()
        sei = self._slices[_SEI]
        neg = self._slices[_NEG]
        growth = y[sei] ** 2 - states[sei, :1] ** 2
        if np.any(growth <= 0):
            return None
        delta = np.sqrt(y[sei] ** 2 + count * growth) - y[sei]
        if np.any(delta > limit * y[sei]):
            return None
        y[neg] -= delta.mean() * self._ratio
        y[sei] += delta
        throughput = self._slices["Throughput capacity [A.h]"]
        y[throughput] += count * (y[throughput] - states[throughput, :1])
        if not np.isfinite(y).all() or y[neg].min() <= 0 or y[neg].max() >= 1:
            return None
        return pybamm.Solution(
            np.array([anchor.t[-1] + count * _PERIOD]), y, self._model, anchor.all_inputs[-1]
        )

    def run(self, spec: Cycling) -> AgingTrace:
        """Reject unsafe jumps locally. Restart in full on a failed accelerated solve."""
        try:
            return self._run(spec)
        except (pybamm.SolverError, RuntimeError):
            if spec.stride == 1:
                raise
            full = self._run(spec.model_copy(update={"stride": 1}))
            return replace(full, fallbacks=1)

    def _run(self, spec: Cycling) -> AgingTrace:
        inputs = {_D: spec.diffusivity_m2_s, "peak": spec.peak_a}
        solution = None
        cycle = fallbacks = 0
        anchors, volts, losses, totals = [], [], [], []
        while cycle < spec.cycles:
            skip = min(spec.stride - 1, spec.cycles - cycle - 1) if cycle >= 2 else 0
            start = solution
            if skip:
                start = self._jump(solution, skip, spec.max_sei_fraction)
                if start is None:
                    start, skip = solution, 0
                    fallbacks += 1
            solution = self._solver.step(
                start,
                self._model,
                _PERIOD,
                t_interp=np.linspace(0, _PERIOD, 25),
                inputs=inputs,
                save=False,
            )
            if solution.termination != "final time":
                raise RuntimeError(f"Stopped after cycle {cycle}: {solution.termination}")
            cycle += skip + 1
            anchors.append(cycle)
            volts.append(solution["Voltage [V]"].entries)
            loss = solution["Loss of lithium to negative SEI [mol]"].entries
            total = solution["Total lithium in particles [mol]"].entries + loss
            totals.extend(total)
            losses.append(loss[-1])
        error = float(np.max(np.abs(np.asarray(totals) - totals[0])))
        if not np.isfinite(volts).all() or not error <= 1e-6:
            raise RuntimeError("Nonfinite voltage or lithium balance failure")
        return AgingTrace(tuple(anchors), np.array(volts), np.array(losses), error, fallbacks)
