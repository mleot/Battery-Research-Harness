"""Run a frozen network and optionally feed its conservative target back to PyBaMM."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from battery.ml.field_constraints import RADIAL, FieldOptions, FieldResult, Geometry, constrain
from battery.ml.joint_design import spatial
from battery.ml.joint_metrics import predict
from battery.ml.joint_network import JointResidual
from battery.ml.solver_checks import OUTPUTS, SolverChecks, check_solver
from battery.ml.state_design import FIELDS, features
from battery.simulation.feedback import ElectrolyteTarget
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator


@dataclass(frozen=True)
class HybridResult:
    voltage_v: dict[str, np.ndarray]
    fields_mol_m3: dict[str, np.ndarray]
    constraints: FieldResult
    solver_checks: dict[str, SolverChecks]
    transfer_axes: tuple[str, ...]
    elapsed_s: dict[str, float]


def run_hybrid(
    spec: SimulationSpec,
    q: np.ndarray,
    ensemble: tuple[JointResidual, ...],
    options: FieldOptions,
    *,
    temperature_k: float = 298.15,
) -> HybridResult:
    """No reference labels needed. Keep solver and learned voltages separately accessible."""
    if (
        spec != SimulationSpec(experiment=spec.experiment, initial_soc=spec.initial_soc)
        or q.shape != (4,)
        or not np.isfinite(q).all()
        or np.any(abs(q) > 0.25)
        or not ensemble
        or any(m.arm != options.arm for m in ensemble)
    ):
        raise ValueError(
            "require a standard Chen2020 recipe, supported log ratios and matching ensemble"
        )
    program = spec.experiment
    axes = tuple(
        k
        for k, changed in (
            ("soc", spec.initial_soc != 0.75),
            ("temperature", temperature_k != 298.15),
            ("charging", max(program.current_a) > 0),
            ("current", min(program.current_a) < -5.98),
            ("grid", program.time_s != tuple(np.linspace(0, 1200, 81))),
        )
        if changed
    )
    if axes and not options.allow_transfer:
        raise ValueError(f"untrained conditions {axes}, explicitly set allow_transfer for research")
    start = perf_counter()
    low_spec = spec.model_copy(update={"requested_fields": (*OUTPUTS, *FIELDS, *RADIAL)})
    trace = Simulator(low_spec, COORDINATES, temperature_k=temperature_k).solve(q)
    low = spatial(trace)
    checks = {"SPMe": check_solver(trace, temperature_k, options)}
    elapsed = {"SPMe": perf_counter() - start}
    x = features(program, trace, q)
    volts, profiles = predict({options.arm: ensemble}, x, low)
    raw = profiles[options.arm]
    radial = np.stack([trace.fields[k].T for k in RADIAL], axis=1)
    if not np.allclose(radial[:, :, -1], low[:, :2, 0], rtol=1e-9, atol=1e-8):
        raise ValueError("expected outer radial cell matching the SPMe surface")
    corrected = constrain(raw, low, radial, Geometry.chen(), options)
    elapsed["projected"] = perf_counter() - start
    fields = {"SPMe": low, "raw": raw, "projected": corrected.concentration_mol_m3}
    voltage = {"SPMe": trace.voltage_v, "network": volts[options.arm]}
    if options.feedback_tau_s is not None:
        experiment = spec.model_copy(update={"requested_fields": OUTPUTS})
        goal = fields["projected"][:, 2:].reshape(len(low), 60)
        feedback = ElectrolyteTarget(
            experiment, tuple(q), temperature_k, goal, options.feedback_tau_s
        )
        solved = Simulator(
            experiment, COORDINATES, temperature_k=temperature_k, feedback=feedback
        ).solve(q)
        checks["feedback"] = check_solver(solved, temperature_k, options)
        voltage["feedback"] = solved.voltage_v
        # Report the actual feedback solver outputs, including its unchanged SPMe particles.
        fields["feedback"] = spatial(solved)
        elapsed["feedback"] = perf_counter() - start
    return HybridResult(voltage, fields, corrected, checks, axes, elapsed)
