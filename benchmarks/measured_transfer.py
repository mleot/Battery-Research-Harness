"""Replay all six step-29 discharges from the pinned FZJ HPPC release."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from battery.ml.field_constraints import FieldOptions
from battery.ml.measured_transfer import evaluate_window
from battery.tools.citations import citation_records
from benchmarks.hybrid_weights import load_ensemble
from benchmarks.measured_dcr import FZJ_HPPC_SHA256, RELEASE_DOI
from benchmarks.state_fit import digest


def run(source: Path, weights: Path, options: FieldOptions) -> dict:
    if digest(source) != FZJ_HPPC_SHA256:
        raise ValueError("unexpected FZJ HPPC revision")
    models = load_ensemble(weights, options.arm)
    with source.open() as file:
        rows = list(csv.DictReader(file))
    starts = [
        i for i, r in enumerate(rows) if r["step_id"] == "29" and rows[i - 1]["step_id"] == "26"
    ]
    if len(starts) != 6:
        raise ValueError("unexpected FZJ step count")
    scores = []
    for start in starts:
        window = rows[start : start + 1210]
        release = next(i for i, r in enumerate(window) if r["step_id"] == "30")
        t, current, v = (
            np.array([float(r[k]) for r in window])
            for k in ("test_time_second", "current_ampere", "voltage_volt")
        )
        scores.append(
            evaluate_window(start, t - t[0], current, v, release, models, options).model_dump()
        )
    return dict(
        citations=citation_records("chen2020"),
        doi=RELEASE_DOI,
        source=FZJ_HPPC_SHA256,
        checkpoint=digest(weights),
        options=options.model_dump(),
        scores=scores,
        median_rmse_mv={
            k: np.median([s["rmse_mv"][k] for s in scores]) for k in scores[0]["rmse_mv"]
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=Path("examples/generated/joint-001/weights.npz")
    )
    parser.add_argument("--feedback-tau-s", type=float)
    parser.add_argument("--limit-solid", action="store_true")
    parser.add_argument("--arm", choices=("joint", "spatial"), default="joint")
    args = parser.parse_args()
    options = FieldOptions(
        arm=args.arm,
        limit_solid=args.limit_solid,
        allow_transfer=True,
        feedback_tau_s=args.feedback_tau_s,
    )
    print(json.dumps(run(args.source, args.weights, options), indent=2, allow_nan=False))
