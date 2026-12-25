"""Local, unguarded research inference with one verified operator from a completed queue."""

import argparse
import json
from pathlib import Path

from battery.ml.study_metrics import simulate_drive
from benchmarks.lab_report import load_runs
from benchmarks.state_fit import digest


def predict(out: Path, index: int, request: dict) -> dict:
    plan, _, models = load_runs(out)
    if type(index) is not int or not 0 <= index < len(models):
        raise ValueError("select a zero-based trial index from schedule.json")
    return dict(
        trial=plan["trials"][index],
        index=index,
        weights_sha256=digest(out / "weights.npz"),
        purpose="experimental single model without fallback or uncertainty calibration",
        prediction=simulate_drive(models[index], **request),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            predict(args.out, args.index, json.loads(args.request.read_text())), allow_nan=False
        )
    )
