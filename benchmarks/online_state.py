"""Assimilate a noisy voltage prefix, then forecast an entirely unobserved suffix."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from battery.domain.protocol import ProtocolProgram
from battery.ml.online_state import Forecast, Observer, ObserverState, errors, observe
from battery.ml.spme_dynamics import DT, SaltNetwork
from battery.ml.transport_stream import Window, advance
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator
from battery.simulation.spme_operator import SURFACES
from battery.simulation.transport_parameters import TransportParameters
from battery.tools.ensemble import load_transport

TIME = np.arange(0, 1201, DT)
CUT = 600 // DT
PACKET = 30 // DT


def candidate(soc: float, log_d_n: float) -> TransportParameters:
    return TransportParameters(initial_soc=soc, log_ratios=(log_d_n, 0, 0, 0))


SPEC = Observer(
    hypotheses=(candidate(0.55, 0),)
    + tuple(candidate(soc, d) for soc in (0.51, 0.55, 0.59) for d in (-0.24, 0.24))
)


def stream(
    current_a: np.ndarray,
    observations_v: np.ndarray,
    members: tuple[SaltNetwork, ...],
) -> tuple[dict[str, Forecast], list[dict]]:
    """No hidden-state reference or voltage after 600 s enters this function."""
    if observations_v.shape != (CUT // PACKET,) or current_a.shape != TIME.shape:
        raise ValueError("expected 20 endpoint readings and the full current recipe")
    state = first = None
    history = []
    for i, v in enumerate(observations_v):
        sl = slice(i * PACKET, (i + 1) * PACKET + 1)
        update = observe(
            SPEC,
            tuple(TIME[sl]),
            tuple(current_a[sl]),
            members,
            end_voltage_v=float(v),
            previous=state,
        )
        state = ObserverState.model_validate_json(update.state.model_dump_json())
        if i == 0:
            first = state
        history.append(
            dict(
                time_s=int(update.time_s[-1]),
                measurement_v=float(v),
                forecast_v=float(update.forecast.voltage_v[-1]),
                decision=update.observation,
                probabilities=state.probabilities().tolist(),
            )
        )
    # One forecast starting at the seam. The 600 s boundary is excluded from scoring.
    future = observe(SPEC, tuple(TIME[CUT:]), tuple(current_a[CUT:]), members, previous=state)
    np.testing.assert_array_equal(future.time_s, TIME[CUT + 1 :])
    # Post-hoc ablation. Continue from the first observation with no further updates.
    continuation = observe(
        SPEC,
        tuple(TIME[PACKET : CUT + 1]),
        tuple(current_a[PACKET : CUT + 1]),
        members,
        previous=first,
    )
    one_reading = observe(
        SPEC, tuple(TIME[CUT:]), tuple(current_a[CUT:]), members, previous=continuation.state
    )
    nominal = advance(
        Window(
            parameters=SPEC.hypotheses[0],
            time_s=TIME[CUT:],
            current_a=current_a[CUT:],
            previous=state.checkpoints[0],
        ),
        members,
    )
    return dict(
        filtered=future.forecast,
        open_loop=future.open_loop,
        one_reading=one_reading.forecast,
        nominal=Forecast(nominal.voltage_v.mean(axis=0), nominal.stoichiometry),
    ), history


def run() -> dict:
    members, _, digest = load_transport("spme_hybrid")
    pulse = np.interp(
        TIME % 300,
        [0, 5, 105, 110, 160, 165, 265, 270, 300],
        [0, -2.5, -2.5, 0, 0, 2.5, 2.5, 0, 0],
    )
    chirp = 2.1 * np.sin(0.02 * TIME + 0.00008 * TIME**2)
    cases = [
        (name, wave, config, seed, 0)
        for name, wave, offset in (("pulse", pulse, 91200), ("chirp", chirp, 91300))
        for seed, config in enumerate((candidate(0.512, -0.2), candidate(0.588, 0.2)), offset)
    ]
    # Matched controls keep the noise realization and underlying trajectory identical.
    cases.extend(
        [
            ("nominal", pulse, candidate(0.55, 0), 91400, 0),
            ("biased", pulse, candidate(0.55, 0), 91400, 25),
            ("grid_gap", pulse, candidate(0.53, 0), 91500, 0),
        ]
    )
    results = []
    for name, current, truth, seed, bias_mv in cases:
        program = ProtocolProgram(
            protocol_id="observer", revision=1, time_s=TIME, current_a=current
        )
        spec = SimulationSpec(
            experiment=program,
            initial_soc=truth.initial_soc,
            requested_fields=("Voltage [V]", *SURFACES),
        )
        exact = Simulator(spec, COORDINATES).solve(truth.log_ratios)
        noise_mv = np.random.default_rng(seed).normal(bias_mv, SPEC.sensor_sigma_mv, CUT // PACKET)
        prefix = exact.voltage_v[PACKET : CUT + 1 : PACKET] + noise_mv / 1000
        forecasts, history = stream(current, prefix, members)
        target = exact.voltage_v[CUT + 1 :]
        surface = np.column_stack([exact.fields[k] for k in SURFACES])[CUT + 1 :]
        scores = {name: errors(forecast, target, surface) for name, forecast in forecasts.items()}
        row = dict(
            case=name,
            initial_soc=truth.initial_soc,
            log_d_n=truth.log_ratios[0],
            noise_seed=seed,
            sensor_bias_mv=bias_mv,
            assimilated=sum(r["decision"] == "assimilated" for r in history),
            final_probabilities=history[-1]["probabilities"],
            scores=scores,
        )
        if not results:
            row["history"] = history
            row["holdout"] = dict(
                time_s=TIME[CUT + 1 :].tolist(),
                target_v=target.tolist(),
                **{arm + "_v": f.voltage_v.tolist() for arm, f in forecasts.items()},
            )
        results.append(row)
    pooled = {
        arm: {
            key: float(np.sqrt(np.mean([r["scores"][arm][key] ** 2 for r in results[:4]])))
            for key in scores[arm]
        }
        for arm in scores
    }
    improved = all(pooled["filtered"][k] < pooled["open_loop"][k] for k in pooled["filtered"])
    return dict(
        observer=SPEC.model_dump(mode="json"),
        weights_sha256=digest,
        versions={k: version(k) for k in ("numpy", "pybamm")},
        observations_until_s=600,
        holdout_count=len(TIME) - CUT - 1,
        cases=results,
        pooled_off_grid=pooled,
        improved=improved,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["pooled_off_grid"])
