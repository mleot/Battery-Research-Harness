"""Check archived per-case records against a supplied transfer report."""

import argparse
import json
from pathlib import Path

from battery.ml.transfer import TransferStudy
from benchmarks.state_fit import digest
from benchmarks.transfer import report


def verify(records: Path, evidence: Path) -> None:
    expected = json.loads(evidence.read_text())
    if digest(records) != expected["records_sha256"]:
        raise ValueError("record digest mismatch")
    study = TransferStudy.model_validate(expected["settings"])
    replay = report(study, json.loads(records.read_text()))
    if any(expected[k] != v for k, v in replay.items()):
        raise ValueError("comparison differs from the recorded results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    verify(args.records, args.evidence)
    print("Transfer records and scores verified")
