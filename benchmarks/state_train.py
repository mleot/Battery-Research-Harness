"""Fit the two matched ensembles using only the training split, on CPU or Colab."""

import argparse
import json
import subprocess
from pathlib import Path
from uuid import uuid4

from benchmarks.state_fit import digest, fit_archive
from scripts.colab_study import _check_balance

NETWORK = Path(__file__).resolve().parents[1] / "battery/ml/state_network.py"


def colab(directory: Path) -> None:
    """Ship just the training matrix and standalone training source to a fresh T4."""
    expected = json.loads((directory / "design.json").read_text())["train"]
    if digest(directory / "train.npz") != expected:
        raise ValueError("training digest mismatch")

    _check_balance()
    session = "states-" + uuid4().hex[:12]
    (directory / "session.txt").write_text(session + "\n")

    def call(command: str, *args: str) -> None:
        subprocess.run(
            ["colab", command, "-s", session, *args],
            check=True,
            timeout=300,
            stdin=subprocess.DEVNULL,
        )

    try:
        call("new", "--gpu", "T4")
        call("upload", str(directory / "train.npz"), "train.npz")
        call("upload", str(NETWORK), "state_network.py")
        call(
            "exec",
            "--timeout",
            "180",
            "--env",
            f"STATE_TRAIN_DIGEST={expected}",
            "-f",
            str(Path(__file__).with_name("state_fit.py")),
        )
        call("download", "weights.npz", str(directory / "weights.npz"))
    finally:
        call("stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--colab", action="store_true")
    args = parser.parse_args()
    if (args.directory / "weights.npz").exists():
        raise FileExistsError("weights already exist")
    if args.colab:
        colab(args.directory)
    else:
        fit_archive(
            args.directory, "cpu", json.loads((args.directory / "design.json").read_text())["train"]
        )
