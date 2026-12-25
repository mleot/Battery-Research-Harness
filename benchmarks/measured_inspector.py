"""Replay measured holdouts and write one self-contained mobile reader."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile

from battery.ml.drive_cycles import DriveCalibration, predict_holdout
from battery.ml.replay import score_voltage
from benchmarks.drive_cycles import PARTS, PROFILES, read, verified_range

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence/drive-cycles.json"


def verify_gate(record: dict, peak_a: float, above: bool, start_s: float) -> None:
    improves = record["dynamic"]["rmse_mv"] <= 0.9 * min(
        record["spme"]["rmse_mv"], record["static"]["rmse_mv"]
    )
    if (
        record["peak_a"] != peak_a
        or record["start_s"] != start_s
        or record["above_training_peak"] is not above
        or record["improves_by_10pct"] is not improves
        or record["passes"] is not (improves and not above)
    ):
        raise ValueError("stale profile metadata or promotion status")


def replay(cache: Path, evidence: Path = EVIDENCE) -> dict:
    """Require the original holdout and reproduce its full-resolution scores."""
    study = json.loads(evidence.read_text())
    curve = DriveCalibration.model_validate(study["fitted"])
    records = study["held_out"]
    expected = [(cell, name) for cell in ("NMC068", "NMC069") for name in PROFILES[cell]]
    if [(r["cell"], r["profile"]) for r in records] != expected:
        raise ValueError("changed holdout selection")
    with TemporaryFile() as handle:
        for part in PARTS:
            handle.seek(part[1])
            handle.write(verified_range(cache, part, False))
        with ZipFile(handle) as archive:
            for record in records:
                case, start = read(archive, record["cell"], record["profile"])
                if case.drive.source_sha256 != record["source_sha256"]:
                    raise ValueError("changed measured source")
                prediction = predict_holdout(curve, case.drive, allow_peak_extrapolation=True)
                for key in ("spme", "static", "dynamic", "bias_only"):
                    score = score_voltage(
                        case.observed, prediction.time_s, getattr(prediction, key + "_v")
                    )
                    if any(abs(record[key][k] - v) > 1e-5 for k, v in score.model_dump().items()):
                        raise ValueError("holdout replay disagrees with frozen evidence")
                verify_gate(
                    record,
                    -min(case.drive.program.current_a),
                    bool(prediction.above_training_peak),
                    start,
                )
                record.update(
                    time_s=prediction.time_s,
                    current_a=case.drive.program.current_a,
                    measured=case.observed.voltage_v,
                    physics=prediction.spme_v,
                    corrected=prediction.dynamic_v,
                    instantaneous=prediction.static_v,
                )
    if study["passes_all_profiles"] is not all(row["passes"] for row in records):
        raise ValueError("stale aggregate decision")
    return study


def render(study: dict) -> str:
    template = Path(__file__).with_name("measured_inspector.html").read_text()
    payload = json.dumps(study, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return template.replace("__SIMULATION__", payload.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(replay(args.cache)), encoding="utf-8")
