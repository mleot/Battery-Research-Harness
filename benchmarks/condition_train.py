"""Train on CPU or request one short-lived Google Colab T4."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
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
    run_colab(root, expected, "condition", output)


def run_colab(
    root: Path, expected: str, study: str, output: Path, *, time_control: bool = False
) -> None:
    _check_balance()
    session = study + "-" + uuid4().hex[:12]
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
        archive = root / "train.npz"
        if study in ("spme", "lab"):
            # Bound individual requests on slow links. The remote fit verifies
            # the complete digest after reassembly, before reading any arrays.
            with TemporaryDirectory() as tmp, archive.open("rb") as stream:
                index = 0
                while block := stream.read(4 * 1024 * 1024):
                    part = Path(tmp) / f"train.part{index:05d}"
                    part.write_bytes(block)
                    call("upload", str(part), part.name)
                    index += 1
        else:
            call("upload", str(archive), archive.name)
        from benchmarks.lab_fit import SOURCES

        for name in SOURCES if study == "lab" else (f"{study}_training",):
            path = Path(__file__).resolve().parents[1] / f"battery/ml/{name}.py"
            call("upload", str(path), path.name)
        call(
            "exec",
            "--timeout",
            "720" if study in ("spme", "particle", "lab") else "240",
            "--env",
            f"TRAIN_DIGEST={expected}",
            *(["--env", "TIME_CONTROL=1"] if time_control else []),
            "-f",
            str(Path(__file__).with_name(f"{study}_fit.py")),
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
