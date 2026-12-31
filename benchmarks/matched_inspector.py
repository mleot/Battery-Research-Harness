"""Replay the matched SPMe cross experiment from verified lab model archives."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pybamm
import torch

from battery.ml.hybrid_study import ARCHITECTURES, METHODS, Trial
from battery.ml.matched_study import matched_groups, physical_path, verify_diagnostics
from battery.ml.study_metrics import Drive
from battery.simulation.spme_operator import cell
from battery.tools.citations import linked_html
from benchmarks.lab_report import evaluate
from benchmarks.matched_controls import run as run_controls
from benchmarks.matched_viewer import render, write_snapshot

# The first validation, pulse, chirp and constant drives are fixed before scoring.
EXAMPLES = (0, 24, 36, 48)


def combine(records: list[dict]) -> dict:
    """Join matched independent seeds. Only four examples appear in the trajectory view."""
    if len(records) != 3:
        raise ValueError("expected three cross runs with distinct seeds")
    first = records[0]
    setup = first["setup"]
    if (
        set(setup["splits"]) != {"train", "validation", "test"}
        or len(set(setup["splits"].values())) != 3
    ):
        raise ValueError("expected distinct split hashes")
    profiles = first["profiles"]
    if len(profiles) != 56 or [p["split"] for p in profiles] != ["validation"] * 24 + ["test"] * 32:
        raise ValueError("expected 24 validation drives followed by 32 test drives")
    expected = {(name, method) for name in ARCHITECTURES for method in METHODS}
    keys = ("device", "torch", "splits", "sources")
    archives = []
    runs = []
    for record in records:
        if (
            record["version"] != 1
            or any(record["setup"][key] != setup[key] for key in keys)
            or record["profiles"] != profiles
        ):
            raise ValueError("different trainer, device, software, splits or references")
        batch = record["runs"]
        if (
            len(batch) != len(expected)
            or {(run["architecture"], run["method"]) for run in batch} != expected
            or len({run["seed"] for run in batch}) != 1
        ):
            raise ValueError("expected one complete crossed design per seed")
        archives.append(
            dict(
                seed=batch[0]["seed"],
                bundle_sha256=record["setup"]["bundle_sha256"],
                weights_sha256=record["setup"]["weights_sha256"],
            )
        )
        for run in batch:
            config = Trial(**{f.name: run[f.name] for f in fields(Trial)})
            verify_diagnostics(run["history"], config)
            if len(run["predictions"]) != len(profiles):
                raise ValueError("expected aligned predictions")
            # Per-run frontier labels from the original reports are for a different
            # comparison. Recompute membership across matched seed medians below.
            entry = {k: v for k, v in run.items() if k not in ("predictions", "pareto")}
            entry["predictions"] = [run["predictions"][i] for i in EXAMPLES]
            runs.append(entry)
    groups = matched_groups(runs)
    examples = []
    for i in EXAMPLES:
        p = profiles[i]
        drive = Drive.prepare(cell(p["soc"], p["temperature_c"]), np.asarray(p["current_a"]))
        examples.append(dict(**p, **physical_path(drive)))
    return dict(
        version=1,
        setup={
            **{k: setup[k] for k in keys},
            "archives": archives,
            "scoring_pybamm": pybamm.__version__,
        },
        groups=groups,
        profiles=examples,
        runs=runs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", nargs=3, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--fresh-controls",
        action="store_true",
        help="retrain four paired linear arms on the frozen design and evaluate new drives",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.out.exists() or args.out.is_symlink():
        parser.error("choose an unused output directory")
    record = combine([evaluate(args.data, run) for run in args.runs])
    summary = {key: record[key] for key in ("version", "setup", "groups")}
    summary["runs"] = [
        {k: v for k, v in r.items() if k not in ("history", "predictions")} for r in record["runs"]
    ]
    args.out.mkdir(parents=True)
    if args.fresh_controls:
        controls = run_controls(args.data, args.out / "controls", args.runs)
        record["controls"] = controls["summary"]
        summary["controls"] = controls["summary"]
    write_snapshot(record, args.out / "viewer.json.gz")
    html = linked_html(render(record), record)
    (args.out / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (args.out / "index.html").write_text(html)


if __name__ == "__main__":
    main()
