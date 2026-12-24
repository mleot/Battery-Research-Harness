"""Change the recovery checks on a stored joint run. No new simulation or training."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.acceptance import RecoveryChecks, review
from battery.ml.joint_design import TEST_IDS
from battery.ml.joint_metrics import METHODS
from battery.ml.pilot import Recovery
from benchmarks.joint_data import SPEC
from benchmarks.verify_joint import verify


def run(directory: Path, options: RecoveryChecks) -> dict:
    report = verify(directory)
    results = {}
    with np.load(directory / "test.npz", allow_pickle=False) as data:
        for family in ("stairs", "chirp"):
            indices = [
                i * SPEC.test_draws + j
                for i, p in enumerate(TEST_IDS)
                if p[0] == family
                for j in range(SPEC.test_draws)
            ]
            rows = [
                Recovery.model_validate(
                    json.loads((directory / f"row-{i:02d}.json").read_text())["recovery"]
                )
                for i in indices
            ]
            results[family] = review(
                rows, data["low_j"][indices], data["high_j"][indices], options
            ).model_dump()
    return dict(
        options=options.model_dump(),
        weights=report["sha256"]["weights.npz"],
        results=results,
        passed=all(a["passed"] for a in results.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--candidate", choices=METHODS, default="joint")
    p.add_argument("--baseline", choices=METHODS, default="voltage")
    p.add_argument("--improvement", type=float, default=0.10)
    p.add_argument("--minimum-pairs", type=int, default=8)
    p.add_argument("--max-log-sd", type=float, default=0.1)
    p.add_argument("--screen-truth", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-extra-bounds", action="store_true")
    values = vars(p.parse_args())
    directory = values.pop("directory")
    print(json.dumps(run(directory, RecoveryChecks(**values)), indent=2, allow_nan=False))
