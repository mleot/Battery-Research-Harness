"""Fit the nonlinear SPMe sweep locally or on one temporary Google Colab T4."""

import argparse
import json
from pathlib import Path

from benchmarks.condition_train import run_colab
from benchmarks.spme_fit import fit
from benchmarks.state_fit import digest


def run(root: Path, remote: bool) -> None:
    output = root / "spme.npz"
    if output.exists():
        raise FileExistsError(output)
    expected = json.loads((root / "design.json").read_text())["train"]
    if digest(root / "train.npz") != expected:
        raise ValueError("training archive changed")
    if remote:
        run_colab(root, expected, "spme", output)
    else:
        fit(root, expected, "cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--colab", action="store_true")
    args = parser.parse_args()
    run(args.root, args.colab)
