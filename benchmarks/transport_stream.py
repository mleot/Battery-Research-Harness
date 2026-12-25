"""Compare chunked operator predictions with uninterrupted PyBaMM trajectories."""

import json

import numpy as np

from battery.domain.protocol import ProtocolProgram
from battery.ml.spme_dynamics import DT, rollout
from battery.ml.transport_stream import TransportState, Window, advance
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator
from battery.simulation.spme_operator import SALT, Cell
from battery.simulation.transport_parameters import PorousStack, TransportParameters
from battery.tools.ensemble import load_transport


def compare(config: TransportParameters, current: np.ndarray) -> dict:
    members, _, digest = load_transport("spme_hybrid")
    t = np.arange(len(current)) * DT
    program = ProtocolProgram(protocol_id="stack-transfer", revision=1, time_s=t, current_a=current)
    spec = SimulationSpec(
        experiment=program, initial_soc=config.initial_soc, requested_fields=("Voltage [V]", SALT)
    )
    exact = Simulator(
        spec, COORDINATES, temperature_k=config.temperature_c + 273.15, stack=config.stack
    ).solve(config.log_ratios)
    model = Cell(config.initial_soc, config.temperature_c, parameters=config)
    solid, salt, v = rollout(model, current, members)
    state = None
    rows = []
    for start in range(0, len(t) - 1, 120):
        end = start + 121
        row = advance(
            Window(
                parameters=config, time_s=t[start:end], current_a=current[start:end], previous=state
            ),
            members,
        )
        state = TransportState.model_validate_json(row.state.model_dump_json())
        rows.append(row)
    actual = np.concatenate([r.voltage_v for r in rows], axis=1)
    field = np.concatenate([r.salt_mol_m3 for r in rows], axis=1)
    np.testing.assert_array_equal(np.concatenate([r.time_s for r in rows]), t)
    np.testing.assert_allclose(actual, v, atol=1e-10, rtol=0)
    np.testing.assert_allclose(field, 1000 * salt, atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        np.concatenate([r.stoichiometry for r in rows]), solid, atol=1e-10, rtol=0
    )
    residual = actual.mean(0) - exact.voltage_v
    return dict(
        parameters=config.model_dump(),
        duration_s=int(t[-1]),
        packets=len(rows),
        weights_sha256=digest,
        seam_max_v=float(abs(actual - v).max()),
        voltage_rmse_mv=float(1000 * np.sqrt(np.mean(residual**2))),
        peak_mv=float(1000 * abs(residual).max()),
        max_spread_mv=float(1000 * actual.std(axis=0).max()),
        salt_rmse_mol_m3=float(np.sqrt(np.mean((field.mean(0) - exact.fields[SALT].T) ** 2))),
        max_inventory_drift_mol_m3=float(abs(field @ model.mass - 1000).max()),
    )


def study() -> dict:
    t = np.arange(0, 7201, DT)
    pulse = np.interp(
        t % 1200, [0, 5, 475, 480, 600, 605, 1075, 1080, 1200], [0, -2, -2, 0, 0, 2, 2, 0, 0]
    )
    wave = 1.6 * np.sin(2 * np.pi * t / 900) + 0.5 * np.sin(2 * np.pi * t / 75)
    configs = [
        TransportParameters(initial_soc=0.55),
        TransportParameters(initial_soc=0.6, temperature_c=15, log_ratios=(-0.2, 0.2, 0.1, -0.1)),
        TransportParameters(
            initial_soc=0.5,
            temperature_c=35,
            log_ratios=(0.2, -0.2, -0.1, 0.1),
            stack=PorousStack(
                negative_porosity=0.235,
                positive_porosity=0.31,
                separator_porosity=0.5,
                separator_thickness_m=15e-6,
            ),
        ),
    ]
    result = {
        name: [compare(c, i) for c in configs] for name, i in (("pulse", pulse), ("wave", wave))
    }
    stress = TransportParameters(
        initial_soc=0.55,
        temperature_c=15,
        log_ratios=(-0.5, -0.5, 0.5, 0.5),
        stack=PorousStack(
            negative_porosity=0.15,
            positive_porosity=0.2,
            separator_porosity=0.25,
            separator_thickness_m=30e-6,
        ),
    )
    result["review_stress_discharge"] = [compare(stress, np.full(121, -4.0))]
    return result


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
