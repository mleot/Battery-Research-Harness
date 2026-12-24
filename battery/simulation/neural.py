"""Shared numerical and symbolic inputs to the SPMe electrolyte equation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pybamm

from battery.simulation.models import MeshSpec, ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES, Coordinate
from battery.simulation.solid import attach_particles

if TYPE_CHECKING:
    from battery.simulation.solver import Trajectory

SURF = tuple(
    f"X-averaged {side} particle surface concentration [mol.m-3]"
    for side in ("negative", "positive")
)
BULK = tuple(
    f"Average {side} particle concentration [mol.m-3]" for side in ("negative", "positive")
)
SALT = tuple(
    f"X-averaged {region} electrolyte concentration [mol.m-3]"
    for region in ("negative", "separator", "positive")
)


def features(
    spec: SimulationSpec, trace: Trajectory, q: np.ndarray, temperature_c: float
) -> np.ndarray:
    n = len(trace.time_s)
    if q.shape != (4,) or not np.array_equal(trace.time_s, spec.experiment.time_s):
        raise ValueError("require four log ratios and aligned time grid")
    c = trace.fields
    return np.column_stack(
        [
            spec.experiment.current_a,
            np.full(n, temperature_c),
            *(c[k] for k in SURF),
            *(c[s] - c[b] for s, b in zip(SURF, BULK, strict=True)),
            *(c[k] for k in SALT),
            np.broadcast_to(q, (n, 4)),
        ]
    )


SOURCE = "Neural electrolyte source [mol.m-3.s-1]"


@dataclass(frozen=True)
class Network:
    """Two hidden layers with scaling folded into the exported parameters."""

    w: np.ndarray
    b: np.ndarray
    v: np.ndarray
    c: np.ndarray
    u: np.ndarray
    d: np.ndarray

    def __post_init__(self) -> None:
        if self.d.shape not in ((8,), (101,)):
            raise ValueError("expected eight modes or voltage and five fields")
        shapes = ((32, 13), (32,), (32, 32), (32,), (self.d.size, 32), self.d.shape)
        for a, shape in zip((self.w, self.b, self.v, self.c, self.u, self.d), shapes, strict=True):
            if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
                raise ValueError("invalid network coefficients")

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.w.T + self.b)
        return np.tanh(h @ self.v.T + self.c) @ self.u.T + self.d

    def attach(
        self,
        model: pybamm.BaseBatteryModel,
        values: pybamm.ParameterValues,
        spec: SimulationSpec,
        coordinates: tuple[Coordinate, ...],
        temperature_k: float | None,
        solid: bool = False,
    ) -> None:
        """Couple a zero-mean reaction redistribution into the live salt balance."""
        if (
            self.d.size != 8
            or spec.model != ModelSpec()
            or spec.mesh != MeshSpec()
            or spec.parameters.values
            or coordinates != COORDINATES
            or temperature_k is None
        ):
            raise ValueError(
                "source requires standard Chen2020 SPMe, temperature and four coordinates"
            )
        variables = model.variables

        def avg(name: str) -> pybamm.Symbol:
            return pybamm.Index(variables[name], 0)

        inputs = (
            -variables["Current [A]"],
            pybamm.Scalar(temperature_k - 273.15),
            *(avg(k) for k in SURF),
            *(avg(s) - avg(b) for s, b in zip(SURF, BULK, strict=True)),
            *(avg(k) for k in SALT),
            *(pybamm.InputParameter(k) for k in coordinates),
        )
        h = pybamm.tanh(
            sum(pybamm.Vector(self.w[:, i].copy()) * val for i, val in enumerate(inputs))
            + pybamm.Vector(self.b)
        )
        hidden = pybamm.tanh(pybamm.Matrix(self.v) @ h + pybamm.Vector(self.c))
        modes = pybamm.Matrix(self.u) @ hidden + pybamm.Vector(self.d)

        def electrode(x: pybamm.Symbol, offset: int) -> pybamm.Symbol:
            # Nonconstant cosine modes integrate to zero on each uniform FV mesh.
            return sum(
                pybamm.Index(modes, offset + i, check_size=False) * pybamm.cos(np.pi * (i + 1) * x)
                for i in range(4)
            )

        n = values["Negative electrode thickness [m]"]
        s = values["Separator thickness [m]"]
        p = values["Positive electrode thickness [m]"]
        grid = pybamm.standard_spatial_vars
        negative = electrode(grid.x_n / n, 0)
        positive = electrode((grid.x_p - (n + s)) / p, 4)
        if solid:
            attach_particles(model, values, negative, positive)
        distribution = pybamm.concatenation(
            negative,
            pybamm.FullBroadcast(0, "separator", "current collector"),
            positive,
        )
        source = distribution * (1 - values["Cation transference number"]) / 96485.33212
        state = variables["Porosity times concentration [mol.m-3]"]
        model.rhs[state] = model.rhs[state] + source
        variables[SOURCE] = source
