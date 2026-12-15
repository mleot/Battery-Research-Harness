"""Run the physics notebook on one named Google Colab T4 and verify its outputs."""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

NOTEBOOK = Path(__file__).resolve().parents[1] / "examples/Battery_Physics_ML.ipynb"
ARCHIVE = "battery-physics-results.zip"
REVISION = "48d2ec8d846674e1b82602b6672683035d0086b5"


def _check_balance() -> None:
    # Authentication is interactive only in the separate 'colab usage' command.
    result = subprocess.run(
        ["colab", "usage"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
    )
    if result.returncode:
        raise RuntimeError("Run 'colab usage' in your terminal to check Google sign-in and access.")
    match = re.search(r"Current balance: ([0-9]+(?:\.[0-9]+)?) compute units", result.stdout)
    if not match or float(match[1]) <= 0:
        raise RuntimeError("No positive Colab balance confirmed. Check 'colab usage'.")
    print(result.stdout.strip(), flush=True)


def _download(name: str, output: Path) -> None:
    # Jupyter servers can expose /content or the filesystem root as their root.
    for remote in (ARCHIVE, f"content/{ARCHIVE}"):
        result = subprocess.run(
            ["colab", "download", "-s", name, remote, str(output / ARCHIVE)],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=120,
        )
        if not result.returncode:
            return
    raise RuntimeError("Colab could not retrieve the study ZIP. Check the executed notebook.")


def run_study(output: Path) -> Path:
    """Run once in a new output directory. Raise on any unverified result or cleanup failure."""
    from benchmarks.verify_physics_learning import verify

    if not shutil.which("colab"):
        raise RuntimeError("Install the CLI with 'uv tool install google-colab-cli==0.8.1'.")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    _check_balance()
    output.mkdir(parents=True)
    copy = output / NOTEBOOK.name
    shutil.copyfile(NOTEBOOK, copy)
    name = "battery-" + uuid4().hex[:16]
    (output / "session.txt").write_text(name + "\n")
    print(f"Starting {name}. To inspect, run colab status -s {name}", flush=True)
    try:
        subprocess.run(
            ["colab", "new", "-s", name, "--gpu", "T4"],
            check=True,
            timeout=180,
            stdin=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "colab",
                "exec",
                "-s",
                name,
                "--timeout",
                "600",
                "--env",
                "BATTERY_COLAB_CLI=1",
                "-f",
                str(copy),
            ],
            check=True,
            timeout=1800,
            stdin=subprocess.DEVNULL,
        )
        _download(name, output)
    finally:
        # Allocation can succeed server-side even when the client times out.
        try:
            subprocess.run(
                ["colab", "stop", "-s", name], check=True, timeout=90, stdin=subprocess.DEVNULL
            )
        except (OSError, subprocess.SubprocessError):
            print(
                f"Release unconfirmed. Check 'colab sessions' and retry 'colab stop -s {name}'.",
                file=sys.stderr,
            )
            raise
    if not copy.with_name(copy.stem + "_output.ipynb").is_file():
        raise RuntimeError("Missing executed notebook. Check the installed CLI version.")
    report = verify(output / ARCHIVE)
    runtime = report["runtime"]
    if (
        runtime["revision"] != REVISION
        or runtime["device"] != "cuda"
        or "T4" not in (runtime["accelerator"] or "")
    ):
        raise ValueError("Archive does not match pinned CUDA T4 study")
    path = output / "verified.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New local directory for the notebook, ZIP and evidence"
    )
    args = parser.parse_args()
    print("Verified", run_study(args.output))


if __name__ == "__main__":
    main()
