"""Train locally or on one temporary Google Colab T4 session."""

import argparse
import json
import subprocess
from pathlib import Path
from uuid import uuid4

from benchmarks.joint_fit import fit
from benchmarks.state_fit import digest
from scripts.colab_study import _check_balance

SOURCE = Path(__file__).resolve().parents[1] / "battery/ml"


def run(directory: Path, remote: bool) -> None:
    if (directory / "weights.npz").exists():
        raise FileExistsError("weights already exist")
    expected = json.loads((directory / "design.json").read_text())["train"]
    if digest(directory / "train.npz") != expected:
        raise ValueError("training split mismatch")
    if not remote:
        fit(directory, "cpu", expected)
        return
    _check_balance()
    session = "joint-" + uuid4().hex[:12]
    (directory / "session.txt").write_text(session + "\n")

    def call(command: str, *args: str) -> None:
        subprocess.run(
            ["colab", command, "-s", session, *args],
            check=True,
            timeout=900 if command == "exec" else 240,
            stdin=subprocess.DEVNULL,
        )

    try:
        call("new", "--gpu", "T4")
        for path in (
            directory / "train.npz",
            SOURCE / "state_network.py",
            SOURCE / "joint_network.py",
        ):
            call("upload", str(path), path.name)
        call(
            "exec",
            "--timeout",
            "240",
            "--env",
            f"JOINT_TRAIN_DIGEST={expected}",
            "-f",
            str(Path(__file__).with_name("joint_fit.py")),
        )
        call("download", "weights.npz", str(directory / "weights.npz"))
    finally:
        call("stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--colab", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.colab)
