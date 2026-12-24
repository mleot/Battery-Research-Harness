"""Replay the released model against the held-out trajectories through the public SDK."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from battery.ml.conditions import Case, cases
from battery.ml.joint_design import SPATIAL
from battery.tools.cell import PredictionRequest, predict_cell
from benchmarks.condition_evaluate import request
from benchmarks.state_fit import digest


def replay(case: Case) -> dict:
    results = {}
    for mode in ("corrected", "coupled", "solid"):
        req = PredictionRequest.model_validate(
            {**request(case).model_dump(), "mode": mode, "include_fields": True}
        )
        output = predict_cell(req)
        if output.prediction is None:
            raise ValueError(output.diagnostics)
        results[mode] = output.prediction
    return results


def run(root: Path, workers: int) -> None:
    design = json.loads((root / "design.json").read_text())
    if digest(root / "test.npz") != design["test"]["sha256"]:
        raise ValueError("changed test split")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        predictions = list(pool.map(replay, cases("test")))
    rows = json.loads((root / "results.json").read_text())
    with np.load(root / "test.npz", allow_pickle=False) as data:
        target, low, fields = data["dfn_v"], data["spme_v"], data["low_fields"]
    for mode in ("corrected", "coupled", "solid"):
        matched = [r for r in rows if r["mode"] == mode]
        if len(matched) != len(predictions):
            raise ValueError("missing rows")
        with np.load(root / f"test-{mode}.npz", allow_pickle=False) as data:
            raw_v, raw_fields = data["voltage_v"], data["fields"]
        for i, row in enumerate(matched):
            p = predictions[i][mode]
            if (
                row["index"] != i
                or p.used != (mode if row["accepted"] else "spme")
                or p.uncertainty is None
            ):
                raise ValueError(f"unexpected decision on {mode} case {i}")
            np.testing.assert_allclose(
                p.voltage_v, raw_v[i] if row["accepted"] else low[i], atol=1e-8, rtol=0
            )
            actual = np.stack([p.concentrations_mol_m3[k] for k in SPATIAL], axis=1)
            np.testing.assert_allclose(
                actual, raw_fields[i] if row["accepted"] else fields[i], atol=1e-5, rtol=0
            )
            row["served_mv"] = 1000 * np.sqrt(np.mean((p.voltage_v - target[i]) ** 2))
        print(mode, len(matched), float(np.median([r["served_mv"] for r in matched])))
    (root / "verified.json").write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.root, args.workers)
