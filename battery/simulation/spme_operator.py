"""State and nonlinear voltage operators from the pinned isothermal Chen2020 SPMe."""

from functools import lru_cache

import casadi as ca
import numpy as np
import pybamm
from scipy.linalg import expm

from battery.simulation.models import ModelSpec, build_model
from battery.simulation.transport_parameters import TransportParameters

SALT = "Electrolyte concentration [mol.m-3]"
SURFACES = tuple(
    f"X-averaged {e} particle surface concentration [mol.m-3]" for e in ("negative", "positive")
)
SOLID = slice(2, 14)
LIQUID = slice(14, 74)


class Cell:
    """Discretize once. Salt coordinates are c / 1000, solids are stoichiometries."""

    def __init__(
        self, soc: float, temperature_c: float, *, parameters: TransportParameters | None = None
    ) -> None:
        if not 0 < soc < 1 or not -20 <= temperature_c <= 60:
            raise ValueError("unsupported initial SOC or temperature")
        model, values = build_model(ModelSpec())
        if parameters is not None:
            if (soc, temperature_c) != (parameters.initial_soc, parameters.temperature_c):
                raise ValueError("inconsistent temperature or SOC")
            parameters.apply(values)
        values["Ambient temperature [K]"] = values["Initial temperature [K]"] = (
            temperature_c + 273.15
        )
        values.set_initial_state(soc, options=model.options)
        values["Current function [A]"] = pybamm.InputParameter("drive")
        sim = pybamm.Simulation(model, parameter_values=values)
        sim.build()
        m = sim.built_model
        self.initial = m.concatenated_initial_conditions.evaluate().flatten()
        names = [v.name for v in m.rhs]
        if (
            names[2:]
            != [s.replace(" surface", "") for s in SURFACES]
            + ["Porosity times concentration [mol.m-3]"]
            or len(self.initial) != 74
        ):
            raise ValueError("unexpected Chen2020 SPMe state layout")
        self.porosity = self.initial[LIQUID]
        dx = np.repeat(
            [
                values[f"{region} thickness [m]"] / 20
                for region in ("Negative electrode", "Separator", "Positive electrode")
            ],
            20,
        )
        resistance = dx / self.porosity**1.5
        self.left = resistance[:-1] / (resistance[:-1] + resistance[1:])
        self.mass = dx * self.porosity
        self.mass /= self.mass.sum()
        state = ca.MX.sym("state", 74)
        # Current is charging-positive. Convert only at the model boundary.
        current = ca.MX.sym("current")
        args = dict(t=ca.MX(0), y=state, inputs={"drive": -current})
        rhs = m.concatenated_rhs.to_casadi(**args)
        voltage = m.get_processed_variable("Voltage [V]").to_casadi(**args)
        self.rhs = ca.Function("rhs", [state, current], [rhs])
        self.readout = ca.Function("readout", [state, current], [voltage])
        self.gradient = ca.Function(
            "gradient", [state, current], [ca.jacobian(voltage, state)[:, LIQUID].T * self.porosity]
        )
        derivatives = ca.Function(
            "linear", [state, current], [ca.jacobian(rhs, state), ca.jacobian(rhs, current)]
        )
        jac, forcing = derivatives(self.initial, 0.0)
        self.solid_a = np.asarray(jac)[SOLID, SOLID]
        self.solid_b = np.asarray(forcing)[SOLID, 0]
        self.a = np.asarray(jac)[LIQUID, LIQUID] * self.porosity[None, :] / self.porosity[:, None]
        self.b = np.asarray(forcing)[LIQUID, 0] / self.porosity

    def states(self, solid: np.ndarray, salt: np.ndarray) -> np.ndarray:
        return np.column_stack((np.zeros((len(solid), 2)), solid, salt * self.porosity)).T

    def voltage(self, solid: np.ndarray, salt: np.ndarray, current_a: np.ndarray) -> np.ndarray:
        """Evaluate PyBaMM's full terminal-voltage expression on the supplied states."""
        return np.asarray(self.readout(self.states(solid, salt), current_a[None, :])).ravel()


@lru_cache(maxsize=12)
def cell(soc: float, temperature_c: float) -> Cell:
    return Cell(soc, temperature_c)


def transition(
    a: np.ndarray, b: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact linear transition with linearly interpolated forcing, including zero modes."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("require positive finite step in seconds")
    n = len(a)
    matrix = np.zeros((n + 2, n + 2))
    matrix[:n, :n] = a
    matrix[:n, n] = b
    matrix[n, n + 1] = 1
    step = expm(matrix * dt)
    end = step[:n, n + 1] / dt
    return step[:n, :n], step[:n, n] - end, end


def linear_states(
    model: Cell,
    current_a: np.ndarray,
    dt: float,
    *,
    initial_solid: np.ndarray | None = None,
    initial_z: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform grid states [profile, time, space]. Resume with solid stoichiometries and linear salt deviations."""

    if current_a.ndim != 2 or current_a.shape[1] < 2 or not np.isfinite(current_a).all():
        raise ValueError("expected finite profiles with at least two samples")

    if (initial_solid is None) != (initial_z is None):
        raise ValueError("supply both initial states or neither")

    def evolve(a: np.ndarray, b: np.ndarray, initial: np.ndarray | None) -> np.ndarray:
        step, start, end = transition(a, b, dt)
        y = np.zeros((*current_a.shape, len(a)))
        if initial is not None:
            if initial.shape != y[:, 0].shape or not np.isfinite(initial).all():
                raise ValueError("invalid initial state")
            y[:, 0] = initial
        for i in range(1, current_a.shape[1]):
            y[:, i] = (
                y[:, i - 1] @ step.T
                + current_a[:, i - 1, None] * start
                + current_a[:, i, None] * end
            )
        return y

    ref = model.initial[SOLID]
    if initial_solid is not None and initial_solid.shape != (len(current_a), len(ref)):
        raise ValueError("invalid initial solid state")
    deviation = None if initial_solid is None else initial_solid - ref
    return evolve(model.solid_a, model.solid_b, deviation) + ref, evolve(
        model.a, model.b, initial_z
    )


def residual_matrices(a: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate A g(t) with g linear between samples, avoiding inversion of singular A."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("require positive finite step in seconds")
    n = len(a)
    aug = np.zeros((2 * n, 2 * n))
    aug[:n, :n] = a
    aug[:n, n:] = np.eye(n) / dt
    step = expm(aug * dt)
    e, mean = step[:n, :n], step[:n, n:]
    return e, e - mean, mean - np.eye(n)
