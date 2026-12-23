"""Fit the paired DeepONet sweep on CPU or one short-lived Colab T4."""

import argparse
import json
from pathlib import Path

from benchmarks.condition_train import run_colab
from benchmarks.particle_fit import fit
from benchmarks.state_fit import digest


def run(root: Path, remote: bool, time_control: bool = False) -> None:
    output = root / ("control.npz" if time_control else "operators.npz")
    if output.exists():
        raise FileExistsError(output)
    design = json.loads((root / "design.json").read_text())
    expected = design["train"]
    if digest(root / "train.npz") != expected or design["labels_per_scale"] < 100:
        raise ValueError("expected verified training archive with at least 100 labels per scale")
    if remote:
        run_colab(root, expected, "particle", output, time_control=time_control)
    else:
        fit(root, expected, "cpu", time_control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--colab", action="store_true")
    parser.add_argument(
        "--time-control",
        action="store_true",
        help="Repeat the rough input experiment with temporal Fourier standard deviation 10",
    )
    args = parser.parse_args()
    run(args.root, args.colab, args.time_control)
