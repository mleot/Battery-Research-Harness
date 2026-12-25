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


def render(record: dict) -> str:
    template = Path(__file__).with_name("drive_inspector.html").read_text()
    if template.count("__DRIVE_JSON__") != 1:
        raise ValueError("invalid drive template")
    payload = json.dumps(record, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__DRIVE_JSON__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--html", type=Path, help="also save a standalone drive inspector")
    args = parser.parse_args()
    record = predict(args.out, args.index, json.loads(args.request.read_text()))
    if args.html:
        with args.html.open("x", encoding="utf-8") as output:
            output.write(render(record))
    print(json.dumps(record, allow_nan=False))
