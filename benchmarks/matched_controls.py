"""Compare the selected linear operator with paired single-source and fixed controls."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pybamm
import torch

from battery.ml.hybrid_study import Trial
from battery.ml.matched_study import control_summary, fresh_profiles
from battery.ml.spme_design import inputs, reference
from battery.ml.study_metrics import Drive, aggregate
from battery.simulation.spme_operator import cell
from battery.tools.citations import balance_sources, citation_records
from benchmarks.lab_report import load_runs
from benchmarks.state_fit import digest
from benchmarks.training_lab import launch, prepare


def control_trials(seed: int) -> list[Trial]:
    paired = Trial(architecture="linear", seed=seed, flux=0.1, voltage_slope=0.1)
    return [
        replace(paired, mode="physics"),
        replace(paired, mode="data"),
        paired,
        replace(paired, method="annealing"),
    ]


def _verify_pair(reference_runs: list[Path], arms: Path, seed: int) -> None:
    """Reject a rerun that silently differs from its selected original models."""
    matches = []
    for source in reference_runs:
        plan = json.loads((source / "schedule.json").read_text())
        if plan["trials"][0]["seed"] == seed:
            matches.append((source, plan))
    if len(matches) != 1:
        raise ValueError("expected exactly one matching seed")
    source, plan = matches[0]
    with (
        np.load(source / "weights.npz", allow_pickle=False) as original,
        np.load(arms / "weights.npz", allow_pickle=False) as fresh,
    ):
        for index, spec in enumerate(control_trials(seed)[2:], start=2):
            original_index = plan["trials"].index(asdict(spec))
            prefix = f"{original_index}."
            tensors = {
                k.removeprefix(prefix): original[k] for k in original.files if k.startswith(prefix)
            }
            if not tensors or any(
                not np.array_equal(value, fresh[f"{index}.{name}"])
                for name, value in tensors.items()
            ):
                raise ValueError("linear hybrid replay changed model weights")


def check_fresh(data: Path, currents: np.ndarray) -> None:
    """Reject overlap with any archived profile, even outside the training budget."""
    candidates = {tuple(row) for row in currents}
    if len(candidates) != 24:
        raise ValueError("expected 24 distinct new drives")
    for split in ("train", "validation", "test"):
        with np.load(data / f"{split}.npz", allow_pickle=False) as archive:
            if any(tuple(row) in candidates for row in archive["current"]):
                raise ValueError("fresh drive overlaps reference archive")
            if split == "train":
                # Only latent inputs are stored for virtual training drives.
                virtual = archive["virtual_z"]
                baseline = inputs(currents)["z"].astype(virtual.dtype)
                # Different BLAS batch sizes can change the final few bits.
                for row in baseline:
                    close = np.isclose(virtual[:, -1, 0], row[-1, 0], rtol=1e-6, atol=1e-10)
                    if any(np.allclose(row, v, rtol=1e-6, atol=1e-10) for v in virtual[close]):
                        raise ValueError("fresh drive overlaps virtual archive")


def run(data: Path, out: Path, reference_runs: list[Path] | None = None) -> dict:
    """Fit without challenge labels, freeze the four arms, then solve each new drive once."""
    profiles = fresh_profiles()
    check_fresh(data, np.stack([c for c, _, _ in profiles]))
    out.mkdir(parents=True)
    fitted = []
    records = []
    for seed in (113, 127, 139):
        directory = out / f"seed-{seed}"
        plan = prepare(data, directory, control_trials(seed))
        launch(directory, False)
        _, meta, models = load_runs(directory)
        if reference_runs is not None:
            _verify_pair(reference_runs, directory, seed)
        for trial, result, model in zip(plan["trials"], meta["results"], models, strict=True):
            records.append(
                dict(
                    citations=citation_records(
                        "chen2020", *balance_sources(trial["method"], Trial(**trial).weights())
                    ),
                    config=trial,
                    labels_seen=result["labels_seen"],
                    virtual_seen=result["virtual_seen"],
                    bundle_sha256=plan["bundle"],
                    weights_sha256=digest(directory / "weights.npz"),
                    drives=[],
                )
            )
            fitted.append(model)
    for current, soc, temp in profiles:
        salt, voltage, _, _ = reference((current, soc, temp))
        drive = Drive.prepare(cell(soc, temp), current)
        for record, model in zip(records, fitted, strict=True):
            scores = drive.compare(model, voltage, salt)
            record["drives"].append({k: v for k, v in scores.items() if not isinstance(v, list)})
    for record in records:
        record["metrics"] = aggregate(record["drives"])
    report = dict(
        version=1,
        pybamm=pybamm.__version__,
        torch=str(torch.__version__),
        splits=plan["splits"],
        sources=plan["sources"],
        forcing_seed=9432026,
        settings=[[soc, temp] for _, soc, temp in profiles],
        runs=records,
        summary=control_summary(records),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.out)
