"""Optional conservative electrolyte relaxation for a prescribed SPMe experiment."""

from dataclasses import dataclass

import numpy as np
import pybamm

from battery.simulation.models import MeshSpec, ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES, Coordinate

REGIONS = ("Negative electrode", "Separator", "Positive electrode")


@dataclass(frozen=True)
class ElectrolyteGrid:
    width_m: np.ndarray
    porosity: np.ndarray
    transport: np.ndarray

    @classmethod
    def from_values(cls, values: pybamm.ParameterValues) -> "ElectrolyteGrid":
        width = np.array([values[f"{k} thickness [m]"] for k in REGIONS]) / 20
        eps = np.array([values[f"{k} porosity"] for k in REGIONS])
        b = np.array([values[f"{k} Bruggeman coefficient (electrolyte)"] for k in REGIONS])
        return cls(width, eps, eps**b)

    @property
    def capacity_m(self) -> np.ndarray:
        return np.repeat(self.width_m * self.porosity, 20)


@dataclass(frozen=True)
class ElectrolyteTarget:
    experiment: SimulationSpec
    q: tuple[float, ...]
    temperature_k: float
    concentration_mol_m3: np.ndarray
    tau_s: float

    def attach(
        self,
        model: pybamm.BaseModel,
        values: pybamm.ParameterValues,
        spec: SimulationSpec,
        coordinates: tuple[Coordinate, ...],
        temperature_k: float | None,
    ) -> None:
        """Add a zero-integral source. Keep the original boundary conditions."""
        times = np.asarray(spec.experiment.time_s)
        target = self.concentration_mol_m3
        if (
            spec != self.experiment
            or spec.model != ModelSpec()
            or spec.mesh != MeshSpec()
            or coordinates != COORDINATES
            or len(self.q) != 4
            or not np.isfinite(self.q).all()
            or temperature_k != self.temperature_k
            or not np.isfinite(self.tau_s)
            or self.tau_s <= 0
            or target.shape != (len(times), 60)
            or not np.isfinite(target).all()
            or np.any(target <= 0)
        ):
            raise ValueError(
                "expected matched SPMe target, conditions and positive relaxation time"
            )
        grid = ElectrolyteGrid.from_values(values)
        mass = target @ grid.capacity_m
        if not np.allclose(mass, mass[0], rtol=1e-10, atol=0) or not np.allclose(
            target[0], values["Initial concentration in electrolyte [mol.m-3]"], rtol=1e-10, atol=0
        ):
            raise ValueError("electrolyte target must preserve initial conditions and inventory")
        dx = np.repeat(grid.width_m, 20)
        centers = np.cumsum(dx) - dx / 2
        state = model.variables["Porosity times concentration [mol.m-3]"]
        clock = pybamm.FullBroadcast(pybamm.t, broadcast_domains=state.domains)
        desired = pybamm.Interpolant(
            (centers, times), target.T.copy(), [pybamm.standard_spatial_vars.x, clock]
        )
        error = model.variables["Porosity"] * desired - state
        # The live state enters the RHS. Subtract the spatial mean of the source
        # in bulk-volume units, so even integration drift cannot inject lithium.
        model.rhs[state] = model.rhs[state] + (error - pybamm.x_average(error)) / self.tau_s
