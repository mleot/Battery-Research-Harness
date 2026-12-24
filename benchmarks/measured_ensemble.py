"""Score released modes on two pinned Battery Data Alliance measurement files."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from battery.data.adapters.bda import (
    FARADAY_RATE_FILENAME,
    FARADAY_RATE_SHA256,
    normalize_faraday_current,
)
from battery.data.adapters.bdf import scan_bdf_cycling
from battery.ml.adaptive import PredictionSpec
from battery.ml.measured_transfer import measured_recipe
from battery.ml.replay import (
    VoltageSamples,
    VoltageScore,
    adjusted_rmse_mv,
    continuous_discharge,
    discharge_windows,
    score_voltage,
)
from battery.tools.cell import ReplayRequest, replay_cell
from benchmarks.measured_dcr import FZJ_HPPC_SHA256, RELEASE_DOI
from benchmarks.state_fit import digest


def inputs(directory: Path) -> list[tuple[str, int, ReplayRequest]]:
    faraday = directory / FARADAY_RATE_FILENAME
    fzj = directory / "FZJ__INR21700__20250606__HPPC__25degC__Digatron.bdf.csv"
    if digest(faraday) != FARADAY_RATE_SHA256:
        raise ValueError("unexpected source revision")
    step = normalize_faraday_current(scan_bdf_cycling(faraday).collect()).filter(
        pl.col("step_count") == 7
    )
    t = step["test_time_second"].to_numpy()
    starts = tuple(range(9600, 24000, 1200))
    windows = discharge_windows(
        t - t[0],
        step["current_ampere"].to_numpy(),
        step["voltage_volt"].to_numpy(),
        step["ambient_temperature_celsius"].to_numpy(),
        starts,
        5.0,
    )
    result = [
        ("faraday", start, ReplayRequest(profile=p, samples=y, source_sha256=FARADAY_RATE_SHA256))
        for start, (p, y) in zip(starts, windows, strict=True)
    ]
    return result + fzj_windows(fzj)


def fzj_windows(fzj: Path, *, grid_s: int | None = None) -> list[tuple[str, int, ReplayRequest]]:
    if digest(fzj) != FZJ_HPPC_SHA256:
        raise ValueError("unexpected FZJ revision")
    result = []
    with fzj.open() as file:
        rows = list(csv.DictReader(file))
    indices = [
        i for i, r in enumerate(rows) if r["step_id"] == "29" and rows[i - 1]["step_id"] == "26"
    ]
    if len(indices) != 6:
        raise ValueError("unexpected step count")
    for start in indices:
        window = rows[start : start + 1210]
        release = next(i for i, r in enumerate(window) if r["step_id"] == "30")
        t, current, v = (
            np.array([float(r[k]) for r in window])
            for k in ("test_time_second", "current_ampere", "voltage_volt")
        )
        t = t - t[0]
        spec = measured_recipe(t, current, v[0], release)
        grid = spec.experiment.time_s if grid_s is None else np.arange(0, 1201, grid_s)
        profile = PredictionSpec(
            initial_soc=spec.initial_soc,
            time_s=grid,
            current_a=np.interp(grid, t, current),
        )
        mask = (t > 0) & (t <= 1200)
        result.append(
            (
                "fzj",
                start,
                ReplayRequest(
                    profile=profile,
                    samples=VoltageSamples(time_s=t[mask], voltage_v=v[mask]),
                    source_sha256=FZJ_HPPC_SHA256,
                ),
            )
        )
    return result


def replay(case: tuple[str, int, ReplayRequest]) -> dict:
    name, start, r = case
    record = dict(
        dataset=name,
        start=start,
        initial_soc=r.profile.initial_soc,
        temperature_c=r.profile.temperature_c,
        source_sha256=r.source_sha256,
    )
    for mode in ("spme", "dfn", "corrected", "coupled", "solid"):
        req = r.model_copy(update={"profile": r.profile.model_copy(update={"mode": mode})})
        result = replay_cell(req)
        if result.prediction is None:
            record[mode] = {"failure": [d.message for d in result.diagnostics]}
        else:
            record[mode] = dict(
                used=result.prediction.used,
                diagnostics=[d.code for d in result.diagnostics],
                reasons=result.prediction.fallback_reasons,
                **result.score.model_dump(),
                spread_mv=result.prediction.uncertainty.spread_mv
                if result.prediction.uncertainty
                else None,
            )
    return record


def history_control(
    directory: Path, cases: list[tuple[str, int, ReplayRequest]], rows: list[dict]
) -> dict:
    source = directory / FARADAY_RATE_FILENAME
    if digest(source) != FARADAY_RATE_SHA256:
        raise ValueError("unexpected Faraday revision")
    step = normalize_faraday_current(scan_bdf_cycling(source).collect()).filter(
        pl.col("step_count") == 7
    )
    t = step["test_time_second"].to_numpy()
    t = t - t[0]
    keep = t < 24031
    temp = float(step["ambient_temperature_celsius"][0])
    v = continuous_discharge(t[keep], step["current_ampere"].to_numpy()[keep], temp)
    for (name, start, req), row in zip(cases, rows, strict=True):
        if name == "faraday":
            row["continuous_spme"] = score_voltage(
                req.samples, tuple(t[keep] - start), v
            ).model_dump()
    faraday = [r for r in rows if r["dataset"] == "faraday"]
    result = {}
    for mode in ("spme", "dfn", "corrected", "coupled", "solid", "continuous_spme"):
        if any("failure" in r[mode] for r in faraday):
            continue
        scores = [
            VoltageScore.model_validate({k: r[mode][k] for k in VoltageScore.model_fields})
            for r in faraday
        ]
        offset = np.average([s.bias_mv for s in scores[:4]], weights=[s.count for s in scores[:4]])
        result[mode] = dict(
            offset_mv=offset,
            raw_mv=np.median([s.rmse_mv for s in scores[4:]]),
            adjusted_mv=np.median([adjusted_rmse_mv(s, offset) for s in scores[4:]]),
        )
    return dict(temperature_c=temp, calibration_count=4, held_out_count=8, comparison=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cases = inputs(args.directory)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(replay, cases))
    control = history_control(args.directory, cases, rows)
    print(
        json.dumps(
            dict(doi=RELEASE_DOI, windows=rows, exploratory=control), indent=2, allow_nan=False
        )
    )
