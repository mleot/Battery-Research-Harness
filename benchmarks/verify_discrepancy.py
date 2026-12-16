"""Replay fit selection and confirmation from local results, without solving or training."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from benchmarks.confirm_discrepancy import ROOT, SPEC
from benchmarks.confirm_discrepancy import summarize as confirm
from benchmarks.discrepancy import FAMILIES, GROUPS, digest, summarize
from benchmarks.discrepancy_reference import read_reference
from benchmarks.recovery_reference import source_digest


def _check(path: Path, expected: str) -> None:
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"artifact digest mismatch for {path.name}")


def verify(directory: Path) -> dict:
    study = directory / "comparison"
    summary = json.loads((study / "summary.json").read_text())
    required = {"controls.json"}
    for family in FAMILIES:
        required.add(f"comparison/{family}.npz")
        required.update(f"comparison/{family}-{group}.json" for group in GROUPS)
    if set(summary["artifacts"]) != required:
        raise ValueError("unexpected comparison artifacts")
    for name, expected in summary["artifacts"].items():
        _check(directory / name, expected)
    ref = read_reference(directory / "controls.json")
    if (
        summary["source_sha256"] != digest()
        or summary["control_source_sha256"] != ref.source_sha256
        or summary["settings"] != ref.spec.model_dump(mode="json")
    ):
        raise ValueError("comparison provenance differs")
    for f in FAMILIES:
        for key, model in (("spme", "SPMe"), ("dfn", "DFN")):
            if summary["calibration"][f][key] != ref.spec.recipe(f, model).model_dump(mode="json"):
                raise ValueError("calibration recipe differs")
    # Normalize Pydantic tuples to the arrays persisted in JSON.
    replay = json.loads(json.dumps(summarize(ref, study), allow_nan=False))
    if any(summary[k] != v for k, v in replay.items()):
        raise ValueError("comparison scores or selection differ")
    result = {"selection": replay["decision"]}
    confirmation = directory / "confirmation"
    if confirmation.exists():
        if replay["decision"]["selected"] != "tangent":
            raise ValueError("tangent correction was not selected")
        report = json.loads((confirmation / "summary.json").read_text())
        path = confirmation / "attempts.json"
        _check(path, report["attempts_sha256"])
        source = source_digest(
            (
                ROOT / "benchmarks/confirm_discrepancy.py",
                ROOT / "battery/ml/corrected_operator.py",
                ROOT / "battery/ml/anchored.py",
            )
        )
        if (
            report["source_sha256"] != source
            or report["settings"] != SPEC.model_dump(mode="json")
            or report["controls_source_sha256"] != ref.source_sha256
            or report["comparison_source_sha256"] != digest()
        ):
            raise ValueError("confirmation provenance differs")
        values = json.loads(json.dumps(confirm(json.loads(path.read_text())), allow_nan=False))
        if any(report[k] != v for k, v in values.items()):
            raise ValueError("confirmation scores differ")
        result["confirmation"] = values["passes"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory), indent=2))
