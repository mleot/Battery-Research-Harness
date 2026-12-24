"""Evaluate concentration profiles using the joint model's noisy inverse estimates."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.joint_design import TEST_IDS, joint_recipe
from battery.ml.joint_metrics import reconstruct
from battery.ml.pilot import Recovery
from benchmarks.joint_data import SPEC
from benchmarks.joint_evaluate import load_models
from benchmarks.state_fit import digest


def run(directory: Path) -> None:
    path = directory / "fitted.npz"
    if path.exists():
        raise FileExistsError("fitted fields already exist")
    models = load_models(directory)["joint"]
    estimates = []
    results = []
    for i in range(len(TEST_IDS) * SPEC.test_draws):
        item = json.loads((directory / f"row-{i:02d}.json").read_text())
        if item["weights"] != digest(directory / "weights.npz") or item["test"] != digest(
            directory / "test.npz"
        ):
            raise ValueError("wrong study artifacts")
        row = Recovery.model_validate(item["recovery"])
        if row.row != i or not row.fits["joint"].estimates:
            raise ValueError("require ordered, successful joint fits")
        q = np.array([e.log_ratio for e in row.fits["joint"].estimates])
        estimates.append(q)
        result = reconstruct(joint_recipe(TEST_IDS[i // SPEC.test_draws]), q, models)
        results.append(result)
    np.savez_compressed(
        path,
        q=np.stack(estimates),
        low=np.stack([r.spme_mol_m3 for r in results]),
        joint=np.stack([r.corrected_mol_m3 for r in results]),
        voltage=np.stack([r.voltage_v for r in results]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
