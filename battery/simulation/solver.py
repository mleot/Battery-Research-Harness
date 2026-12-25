"""Reusable PyBaMM solves for prescribed charging-positive current profiles."""

from dataclasses import dataclass

import numpy as np
import pybamm

from battery.domain.parameter import ScalarParameter
from battery.domain.protocol import ProtocolProgram
from battery.simulation.feedback import ElectrolyteTarget
from battery.simulation.models import SimulationSpec, build_model
from battery.simulation.neural import Network
from battery.simulation.parameters import BACKEND_KEYS, DEFINITIONS, Coordinate
from battery.simulation.transport_parameters import PorousStack


class SimulationError(ValueError):
    """An unsupported model, failed solve or incomplete trajectory."""


def pybamm_current_a(program: ProtocolProgram) -> np.ndarray:
    """PyBaMM takes discharge-positive current. Convert once, at this boundary."""
    return -np.asarray(program.current_a)


@dataclass(frozen=True)
class Trajectory:
    time_s: np.ndarray
    voltage_v: np.ndarray
    fields: dict[str, np.ndarray]
    jacobian_v: np.ndarray | None
    field_jacobians: dict[str, np.ndarray] | None = None


class Simulator:
    """Reuse one discretization across a sweep in q = log(theta / reference)."""

    def __init__(
        self,
        spec: SimulationSpec,
        coordinates: tuple[Coordinate, ...] = (),
        *,
        temperature_k: float | None = None,
        neural_source: Network | None = None,
        solid: bool = False,
        feedback: ElectrolyteTarget | None = None,
        initial_step_s: float | None = None,
        stack: PorousStack | None = None,
    ) -> None:
        if temperature_k is not None and (
            spec.model.options.thermal != "isothermal"
            or not np.isfinite(temperature_k)
            or temperature_k <= 0
        ):
            raise ValueError("require positive isothermal temperature in kelvin")
        if initial_step_s is not None and (not np.isfinite(initial_step_s) or initial_step_s <= 0):
            raise ValueError("require a positive finite initial step in seconds")
        if stack is not None and (
            spec.model.family != "SPMe" or neural_source is not None or feedback is not None
        ):
            raise ValueError("porous stack override requires uncorrected SPMe")
        self.stack = stack
        self.initial_step_s = initial_step_s
        self.temperature_k = temperature_k
        if neural_source is not None and feedback is not None:
            raise ValueError("select only one electrolyte correction")
        if solid and neural_source is None:
            raise ValueError("solid redistribution requires a learned reaction source")
        self.solid = solid
        self.neural_source = neural_source
        self.feedback = feedback
        if len(set(coordinates)) != len(coordinates) or not set(coordinates) <= DEFINITIONS.keys():
            raise ValueError("expected distinct supported coordinates")
        self.spec = spec
        self.coordinates = coordinates
        self.time_s = np.asarray(spec.experiment.time_s)
        try:
            self._prepare()
        except (
            ValueError,
            KeyError,
            NotImplementedError,
            pybamm.OptionError,
            pybamm.ModelError,
            pybamm.SolverError,
        ) as exc:
            raise SimulationError(str(exc)) from exc

    def _prepare(self) -> None:
        spec = self.spec
        model, values = build_model(spec.model)
        if self.stack is not None:
            self.stack.apply(values)
        if self.temperature_k is not None:
            values["Initial temperature [K]"] = self.temperature_k
            values["Ambient temperature [K]"] = self.temperature_k
        if self.feedback is not None:
            self.feedback.attach(model, values, spec, self.coordinates, self.temperature_k)
        if self.neural_source is not None:
            self.neural_source.attach(
                model, values, spec, self.coordinates, self.temperature_k, self.solid
            )
        unknown = set(spec.requested_fields).difference(model.variables)
        if unknown:
            raise SimulationError(f"unknown output fields: {sorted(unknown)}")
        required = {p.name for p in model.parameters if not isinstance(p, pybamm.InputParameter)}
        missing = required.difference(values.keys())
        if missing:
            raise SimulationError(f"missing Chen2020 parameters: {sorted(missing)}")
        for parameter in spec.parameters.values:
            key = BACKEND_KEYS[parameter.parameter_id]
            if key not in required:
                raise SimulationError(f"unused override: {key}")
            values[key] = parameter.value
        # These particle properties do not enter the initial stoichiometry calculation.
        values.set_initial_state(spec.initial_soc, options=model.options)
        overrides = {p.parameter_id: p for p in spec.parameters.values}
        self.reference = tuple(
            overrides[k]
            if k in overrides
            else ScalarParameter(
                parameter_id=k,
                value=values[BACKEND_KEYS[k]],
                unit=DEFINITIONS[k].unit,
                source=spec.parameters.base_reference,
            )
            for k in self.coordinates
        )
        for k in self.coordinates:
            key = BACKEND_KEYS[k]
            if key not in required:
                raise SimulationError(f"unused coordinate: {key}")
            values[key] = values[key] * pybamm.exp(pybamm.InputParameter(k))
        values["Current function [A]"] = pybamm.Interpolant(
            self.time_s, pybamm_current_a(spec.experiment), pybamm.t
        )
        mesh = spec.mesh
        points = model.default_var_pts.copy()
        points.update(
            x_n=mesh.electrode_points,
            x_p=mesh.electrode_points,
            x_s=mesh.separator_points,
            r_n=mesh.particle_points,
            r_p=mesh.particle_points,
        )
        solver = pybamm.IDAKLUSolver(
            rtol=spec.solver.rtol,
            atol=spec.solver.atol,
            options={"dt_init": self.initial_step_s or 0.0},
        )
        self._simulation = pybamm.Simulation(
            model, parameter_values=values, solver=solver, var_pts=points
        )
        self._simulation.build()

    def solve(
        self,
        q: tuple[float, ...] | np.ndarray = (),
        *,
        derivatives: bool = False,
        field_derivatives: bool = False,
    ) -> Trajectory:
        if np.shape(q) != (len(self.coordinates),) or not np.isfinite(q).all():
            raise ValueError("provide one finite log ratio per coordinate")
        if self.feedback is not None and (
            derivatives or field_derivatives or not np.array_equal(q, self.feedback.q)
        ):
            raise ValueError("feedback target is fixed to one parameter draw without derivatives")
        if field_derivatives:
            derivatives = True
        if derivatives and not self.coordinates:
            raise ValueError("derivatives require coordinates")
        inputs = dict(zip(self.coordinates, map(float, q), strict=True))
        try:
            solution = self._simulation.solve(
                # Force integration through each knot. Output interpolation alone can miss a short pulse.
                t_eval=self.time_s,
                t_interp=self.time_s,
                inputs=inputs,
                calculate_sensitivities=derivatives,
            )
            if solution.termination != "final time" or not np.array_equal(solution.t, self.time_s):
                raise SimulationError(f"incomplete trajectory: {solution.termination}")
            fields = {name: solution[name].entries for name in self.spec.requested_fields}
            gradients = {}
            if derivatives:
                # The inverse ML model uses scalar field traces on the voltage grid.
                for name in fields if field_derivatives else ("Voltage [V]",):
                    if fields[name].shape != self.time_s.shape:
                        raise SimulationError("field derivatives require scalar time traces")
                    sensitivities = solution[name].sensitivities
                    gradient = np.column_stack(
                        [np.asarray(sensitivities[k]).reshape(-1) for k in self.coordinates]
                    )
                    if (
                        gradient.shape != (len(self.time_s), len(self.coordinates))
                        or not np.isfinite(gradient).all()
                    ):
                        raise SimulationError("invalid field sensitivity")
                    gradients[name] = gradient
            if any(not np.isfinite(v).all() for v in fields.values()):
                raise SimulationError("non-finite field")
            return Trajectory(
                solution.t,
                fields["Voltage [V]"],
                fields,
                gradients.get("Voltage [V]"),
                gradients if field_derivatives else None,
            )
        except (pybamm.SolverError, pybamm.ModelError, RuntimeError, KeyError, ValueError) as exc:
            raise SimulationError(str(exc)) from exc

    def response(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        result = self.solve(q, derivatives=True)
        assert result.jacobian_v is not None
        return result.voltage_v, result.jacobian_v
