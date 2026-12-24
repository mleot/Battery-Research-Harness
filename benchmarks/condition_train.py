"""Train on CPU or request one short-lived Google Colab T4."""

import argparse
import json
import subprocess
from pathlib import Path
from uuid import uuid4

from benchmarks.condition_fit import fit
from benchmarks.state_fit import digest
from scripts.colab_study import _check_balance


def run(root: Path, remote: bool) -> None:
    output = root / "conditions.npz"
    if output.exists():
        raise FileExistsError(output)
    expected = json.loads((root / "design.json").read_text())["train"]["sha256"]
    if digest(root / "train.npz") != expected:
        raise ValueError("training archive changed")
    if not remote:
        fit(root, expected, "cpu")
        return
    _check_balance()
    session = "conditions-" + uuid4().hex[:12]
    (root / "session.txt").write_text(session + "\n")

    def call(cmd: str, *args: str) -> None:
        subprocess.run(
            ["colab", cmd, "-s", session, *args],
            check=True,
            stdin=subprocess.DEVNULL,
            timeout=900 if cmd == "exec" else 240,
        )

    try:
        call("new", "--gpu", "T4")
        for path in (
            root / "train.npz",
            Path(__file__).resolve().parents[1] / "battery/ml/condition_training.py",
        ):
            call("upload", str(path), path.name)
        call(
            "exec",
            "--timeout",
            "240",
            "--env",
            f"TRAIN_DIGEST={expected}",
            "-f",
            str(Path(__file__).with_name("condition_fit.py")),
        )
        call("download", output.name, str(output))
    finally:
        call("stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--colab", action="store_true")
    args = parser.parse_args()
    run(args.root, args.colab)
