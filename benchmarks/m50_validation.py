"""Freeze cell 02 calibration before evaluating the two other LG M50 cells."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.replay import VoltageSamples, score_voltage
from battery.simulation.calibration import FULL, CellCurve, Discharge, calibrate, withdrawn_ah
from battery.tools.cell import PredictionRequest, predict_cell
from benchmarks.m50_data import DOI, HASHES, read_cell, training


def score(trace: Discharge, curve: CellCurve) -> dict:
    q = withdrawn_ah(trace.time_s, trace.current_a)
    t = np.asarray(trace.time_s)
    take = (q >= 0.5) & (q <= 4)
    samples = VoltageSamples(time_s=t[take], voltage_v=np.asarray(trace.voltage_v)[take])
    end = int(np.searchsorted(q, 4.01))
    if end >= len(t):
        raise ValueError("discharge does not cover evaluation interval")
    knots = np.linspace(0, t[end], 401)
    profile = dict(
        time_s=knots,
        current_a=np.interp(knots, t, trace.current_a),
        temperature_c=trace.temperature_c,
    )
    record = dict(
        temperature_c=trace.temperature_c,
        rested_voltage_v=trace.rested_voltage_v,
        count=len(samples.time_s),
    )
    for name in ("nominal", "capacity_soc", "ocv", "full"):
        if name == "nominal":
            req = PredictionRequest(**profile, initial_soc=FULL)
        else:
            req = PredictionRequest(
                **profile,
                rested_voltage_v=trace.rested_voltage_v,
                rest_s=trace.rest_s,
                cell_calibration=dict(
                    curve=curve,
                    use_ocv=name in ("ocv", "full"),
                    use_resistance=name == "full",
                    allow_rate_extrapolation=abs(np.mean(trace.current_a)) > 3,
                ),
            )
        out = predict_cell(req)
        if not out.prediction:
            record[name] = dict(failure=[d.message for d in out.diagnostics])
            continue
        p = out.prediction
        record[name] = score_voltage(samples, p.time_s, p.voltage_v).model_dump()
        if name == "nominal":
            record["constant"] = score_voltage(
                samples, p.time_s, tuple(np.asarray(p.voltage_v) + curve.constant_shift_v)
            ).model_dump()
        if name == "full":
            record["calibration"] = p.applied_calibration.model_dump()
    return record


def run(directory: Path, download: bool = False, *, train_cell: str = "02") -> dict:
    curve = calibrate(training(directory, download, cell=train_cell))
    rows = []
    held_out = [c for c in HASHES if c != train_cell]
    if len({*HASHES.values()}) != 3 or len(held_out) != 2:
        raise ValueError("require three distinct source files")
    for cell in held_out:
        for step, trace in read_cell(directory, cell, download).items():
            rows.append(dict(cell=cell, step=step, extrapolation=step > 12, **score(trace, curve)))
    expected = {(c, s) for c in held_out for s in (7, 12, 17, 22)}
    if {(r["cell"], r["step"]) for r in rows} != expected:
        raise ValueError("incomplete evaluation")
    passed = all(
        "rmse_mv" in row.get(k, {})
        for row in rows
        if not row["extrapolation"]
        for k in ("nominal", "full", "constant")
    ) and all(
        row["full"]["rmse_mv"] < min(row["constant"]["rmse_mv"], row["nominal"]["rmse_mv"])
        for row in rows
        if not row["extrapolation"]
    )
    return dict(doi=DOI, source_sha256=HASHES, curve=curve.model_dump(), rows=rows, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--train-cell", choices=sorted(HASHES), default="02")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.directory, args.download, train_cell=args.train_cell),
            allow_nan=False,
            indent=2,
        )
    )
