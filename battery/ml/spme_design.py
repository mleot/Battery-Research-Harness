"""Separate randomized forcing, labeled profiles, validation, and dynamic tests."""

import numpy as np

from battery.domain.protocol import ProtocolProgram
from battery.ml.spme_dynamics import DT, TIMES, history
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator
from battery.simulation.spme_operator import SALT, cell, linear_states, residual_matrices


def forcing(count: int, seed: int) -> np.ndarray:
    """Mixture of smooth currents and pulse trains, charging positive."""
    rng = np.random.default_rng(seed)
    profiles = []
    for j in range(count):
        if j % 3 == 0:
            knots = np.linspace(0, 600, rng.integers(5, 25))
            i = np.interp(TIMES, knots, rng.normal(size=len(knots)))
        elif j % 3 == 1:
            i = np.repeat(rng.uniform(-1, 1, 32), rng.integers(4, 23))[: len(TIMES)]
        else:
            i = rng.normal() + np.sin(TIMES / rng.uniform(10, 100) + rng.uniform(0, 6))
        profiles.append(i * rng.uniform(1.0, 4.5) / np.max(abs(i)))
    return np.stack(profiles)


def challenge() -> np.ndarray:
    rng = np.random.default_rng(3418)
    pulses = np.stack(
        [
            rng.choice([-4.0, -1.0, 0.0, 1.0, 4.0], len(TIMES) // 5 + 1).repeat(5)[: len(TIMES)]
            for _ in range(12)
        ]
    )
    chirps = np.array(
        [
            4 * np.sin(phase + 0.01 * TIMES + 0.00012 * TIMES**2)
            for phase in np.arange(12) * np.pi / 6
        ]
    )
    constant = np.repeat(
        np.array([-0.5, 0.5, -1.0, 1.0, -2.5, 2.5, -4.0, 4.0])[:, None], len(TIMES), axis=1
    )
    return np.vstack([pulses, chirps, constant])


def reference(
    row: tuple[np.ndarray, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    current, soc, temp = row
    program = ProtocolProgram(
        protocol_id="spme-operator", revision=1, time_s=TIMES, current_a=current
    )
    spec = SimulationSpec(
        experiment=program, initial_soc=soc, requested_fields=("Voltage [V]", SALT)
    )
    trace = Simulator(spec, temperature_k=temp + 273.15).solve()
    model = cell(soc, temp)
    solid, z = linear_states(model, current[None], DT)
    c = trace.fields[SALT].T / 1000
    voltage = model.voltage(solid[0], c, current)
    if np.max(abs(voltage - trace.voltage_v)) > 2e-6:
        raise ValueError("terminal readout disagrees with PyBaMM")
    gradient = np.asarray(model.gradient(model.states(solid[0], c), current[None, :])).T
    base = model.voltage(solid[0], 1 + z[0], current)
    # Minimum change to the local gradient so the surrogate also interpolates the
    # exact linear-state voltage. This is used for backpropagation only.
    delta = c - 1 - z[0]
    discrepancy = voltage - base - np.sum(gradient * delta, axis=1)
    gradient += delta * (discrepancy / np.maximum(np.sum(delta**2, axis=1), 1e-14))[:, None]
    return c, trace.voltage_v, gradient, base


def conditions(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [rng.choice([0.4, 0.55, 0.7], count), rng.choice([15.0, 25.0, 35.0], count)]
    )


def inputs(current: np.ndarray) -> dict[str, np.ndarray]:
    model = cell(0.55, 25.0)
    _, z = linear_states(model, current, DT)
    return dict(z=z, x=history(z))


def operators() -> dict[str, np.ndarray]:
    model = cell(0.55, 25.0)
    e, start, end = residual_matrices(model.a, DT)
    return dict(step=e, start=start, end=end, mass=model.mass, left=model.left)
