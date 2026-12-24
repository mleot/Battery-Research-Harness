"""Raw transfer to LG M50 discharges and six separate BDA FZJ discharge/rest windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.domain.protocol import ProtocolProgram
from battery.ml.adaptive import TRANSPORT
from battery.ml.replay import VoltageSamples, score_voltage
from battery.ml.spme_dynamics import DT, rollout
from battery.simulation.calibration import FULL, calibrated_program, withdrawn_ah
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator
from battery.simulation.spme_operator import cell
from battery.tools.cell import calibrated_example
from battery.tools.ensemble import TRANSPORT_SHA256, load_transport
from benchmarks.m50_data import HASHES, read_cell
from benchmarks.measured_ensemble import FZJ_HPPC_SHA256, fzj_windows


def compare(
    program: ProtocolProgram, soc: float, temp: float, samples: VoltageSamples, shift: np.ndarray
) -> dict:
    if not np.all(np.diff(program.time_s) == DT):
        raise ValueError("expected dense transport grid")
    result = dict(initial_soc=soc, temperature_c=temp, count=len(samples.time_s))
    for mode in ("spme", "linear", *TRANSPORT):
        try:
            if mode == "spme":
                spec = SimulationSpec(experiment=program, initial_soc=soc)
                volts = Simulator(spec, temperature_k=temp + 273.15).solve().voltage_v
            else:
                members = load_transport(mode)[0] if mode in TRANSPORT else ()
                volts = rollout(cell(soc, temp), np.asarray(program.current_a), members)[2].mean(0)
            result[mode] = score_voltage(samples, program.time_s, tuple(volts + shift)).model_dump()
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            result[mode] = {"failure": str(exc)}
    return result


def evaluate(directory: Path, fzj: Path) -> dict:
    options = calibrated_example().cell_calibration
    if options.curve.source_sha256 != HASHES["02"]:
        raise ValueError("expected fixed cell 02 calibration")
    lg = []
    for name in ("03", "04"):
        traces = read_cell(directory, name)
        for step in (7, 12):
            trace = traces[step]
            t = np.asarray(trace.time_s)
            q = withdrawn_ah(trace.time_s, trace.current_a)
            take = (q >= 0.5) & (q <= 4)
            samples = VoltageSamples(time_s=t[take], voltage_v=np.asarray(trace.voltage_v)[take])
            times = np.arange(0, t[take][-1] + DT, DT)
            p = ProtocolProgram(
                protocol_id="lg-m50",
                revision=1,
                time_s=times,
                current_a=np.interp(times, t, trace.current_a),
            )
            temp = trace.temperature_c
            raw = compare(p, FULL, temp, samples, np.zeros(len(times)))
            soc = options.curve.initial_soc(trace.rested_voltage_v)
            adjusted, shift, _ = calibrated_program(p, soc, temp, options, trace.rested_voltage_v)
            lg.append(
                dict(
                    cell=name,
                    step=step,
                    nominal=raw,
                    calibrated=compare(adjusted, soc, temp, samples, shift),
                )
            )
    windows = []
    for _, start, req in fzj_windows(fzj, grid_s=DT):
        p = req.profile
        windows.append(
            dict(
                start=start,
                **compare(
                    p.program(),
                    p.starting_soc(),
                    p.temperature_c,
                    req.samples,
                    np.zeros(len(p.time_s)),
                ),
            )
        )
    medians = {
        m: float(np.median([r[m]["rmse_mv"] for r in windows]))
        for m in ("spme", "linear", *TRANSPORT)
        if all("rmse_mv" in r[m] for r in windows)
    }
    passed = {
        m: m in medians
        and "spme" in medians
        and medians[m] < medians["spme"]
        and all(
            "rmse_mv" in row[k][m]
            and "rmse_mv" in row[k]["spme"]
            and row[k][m]["rmse_mv"] < row[k]["spme"]["rmse_mv"]
            for k in ("nominal", "calibrated")
            for row in lg
        )
        for m in TRANSPORT
    }
    return dict(
        weights=TRANSPORT_SHA256,
        source=dict(**HASHES, fzj=FZJ_HPPC_SHA256),
        dt_s=DT,
        lg=lg,
        fzj=windows,
        fzj_median_mv=medians,
        passed=passed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("fzj", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory, args.fzj), allow_nan=False, indent=2))
