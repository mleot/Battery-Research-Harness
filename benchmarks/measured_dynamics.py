"""Fit a measured SPMe residual on LG cell 02 and replay two independent cells."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from battery.ml import measured_dynamics
from battery.ml.measured_dynamics import Drive, DynamicsCurve, fit, predict, start
from battery.ml.replay import VoltageSamples, score_voltage
from battery.simulation.calibration import (
    CalibrationOptions,
    CellCurve,
    calibrate,
    calibrated_program,
)
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.parameters import ParameterSet
from battery.simulation.solver import Simulator
from battery.tools.citations import citation_records
from benchmarks.m50_data import DOI, HASHES, read_cell, training
from benchmarks.measured_dcr import FZJ_HPPC_SHA256, RELEASE_DOI
from benchmarks.measured_ensemble import fzj_windows


def compare(
    curve: DynamicsCurve,
    drive: Drive,
    target: VoltageSamples,
    *,
    allow_extrapolation: bool = False,
) -> dict:
    prediction = predict(curve, drive, allow_extrapolation=allow_extrapolation)
    metrics = {}
    for name in ("spme", "static", "dynamic"):
        volts = getattr(prediction, name + "_v")
        metrics[name] = score_voltage(target, prediction.time_s, volts).model_dump()
    return dict(
        initial_soc=drive.initial_soc,
        temperature_c=drive.temperature_c,
        last_sample_s=target.time_s[-1],
        extrapolation=prediction.extrapolation,
        **metrics,
    )


def prior_score(prior: CellCurve, drive: Drive, rest_v: float, target: VoltageSamples) -> dict:
    """The existing cell-02 calibration has its own rested-voltage initialization."""
    soc = prior.initial_soc(rest_v)
    adjusted, shift, _ = calibrated_program(
        drive.program, soc, drive.temperature_c, CalibrationOptions(curve=prior), rest_v
    )
    trace = Simulator(
        SimulationSpec(experiment=adjusted, initial_soc=soc),
        temperature_k=drive.temperature_c + 273.15,
    ).solve()
    return score_voltage(target, adjusted.time_s, tuple(trace.voltage_v + shift)).model_dump()


def run(directory: Path, *, download: bool = False, fzj: Path | None = None) -> dict:
    if len(set(HASHES.values())) != 3:
        raise ValueError("require three distinct LG source files")
    train = training(directory, download, cell="02")
    curve = fit(train)
    prior = calibrate(train)
    training_rows = []
    for step, trace in ((7, train.slow), (12, train.fast)):
        _, samples = start(trace)
        training_rows.append(
            dict(
                step=step,
                count=len(samples.time_s),
                last_sample_s=samples.time_s[-1],
                temperature_c=trace.temperature_c,
                rest_s=trace.rest_s,
            )
        )
    rows = []
    for cell in ("03", "04"):
        curve.check_holdout(f"LGM50_cell{cell}", HASHES[cell])
        traces = read_cell(directory, cell, download)
        for step in (7, 12):
            trace = traces[step]
            drive, target = start(trace)
            row = dict(cell=cell, step=step, **compare(curve, drive, target))
            row["prior"] = prior_score(prior, drive, trace.rested_voltage_v, target)
            rows.append(row)
    external = []
    if fzj is not None:
        curve.check_holdout("FZJ_INR21700", FZJ_HPPC_SHA256)
        for _, index, case in fzj_windows(fzj):
            p = case.profile
            drive = Drive(
                family="FZJ_INR21700",
                program=p.program(),
                temperature_c=p.temperature_c,
                initial_soc=p.starting_soc(),
            )
            external.append(
                dict(
                    start_row=index, **compare(curve, drive, case.samples, allow_extrapolation=True)
                )
            )
    sources = (Path(measured_dynamics.__file__), Path(__file__))
    return dict(
        citations=citation_records("m50-calibration"),
        method_sha256=sha256(b"".join(path.read_bytes() for path in sources)).hexdigest(),
        model=ModelSpec().model_dump(),
        parameters=ParameterSet().model_dump(),
        doi=DOI,
        source_sha256=HASHES,
        training=training_rows,
        curve=curve.model_dump(),
        held_out=rows,
        beats_raw_and_static_by_10pct=all(
            r["dynamic"]["rmse_mv"] <= 0.9 * min(r["spme"]["rmse_mv"], r["static"]["rmse_mv"])
            for r in rows
        ),
        beats_prior=all(r["dynamic"]["rmse_mv"] < r["prior"]["rmse_mv"] for r in rows),
        external=dict(doi=RELEASE_DOI, source_sha256=FZJ_HPPC_SHA256, windows=external)
        if external
        else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--fzj", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.directory, download=args.download, fzj=args.fzj), indent=2, allow_nan=False
        )
    )
