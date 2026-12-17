"""Calibrate on independent trajectories before opening the final test labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from battery.ml.adaptive import PredictionSpec, calibrate, estimate, uncertainty
from battery.ml.conditions import Case, cases
from battery.tools.ensemble import decode
from benchmarks.state_fit import digest


def request(case: Case) -> PredictionSpec:
    return PredictionSpec(
        initial_soc=case.soc,
        temperature_c=case.temperature_c,
        log_ratios=case.q,
        current_a=case.experiment().current_a,
        time_s=case.experiment().time_s,
    )


def candidates(root: Path, case: Case, train: str) -> dict:
    spec = request(case)
    if spec.outside():
        raise ValueError(spec.outside())
    data = (root / "conditions.npz").read_bytes()
    return {
        name: estimate(spec, name, decode(data, name, train))
        for name in ("corrected", "coupled", "solid")
    }


def run(root: Path, workers: int) -> None:
    design = json.loads((root / "design.json").read_text())
    train = design["train"]["sha256"]
    path = root / "conditions.npz"
    manifest = {"weights_sha256": digest(path), "train_sha256": train, "calibration": {}}
    if train != digest(root / "train.npz"):
        raise ValueError("unexpected training split")
    gates = {}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("calibration", "test"):
            inputs = cases(split)
            labels = root / f"{split}.npz"
            if (
                [c.model_dump(mode="json") for c in inputs] != design[split]["cases"]
                or digest(labels) != design[split]["sha256"]
                or digest(path) != manifest["weights_sha256"]
            ):
                raise ValueError("changed evaluation inputs")
            predictions = []
            for i, result in enumerate(
                pool.map(candidates, [root] * len(inputs), inputs, [train] * len(inputs))
            ):
                predictions.append(result)
                if i % 12 == 11:
                    print(split, i + 1, flush=True)
            with np.load(labels, allow_pickle=False) as data:
                target, baseline = data["dfn_v"], data["spme_v"]
                high, low = data["high_fields"], data["low_fields"]
            for mode in ("corrected", "coupled", "solid"):
                volts = np.stack([p[mode].voltage_v for p in predictions])
                fields = np.stack([p[mode].fields for p in predictions])
                spread = np.array([p[mode].spread_mv for p in predictions])
                error = np.sqrt(((volts - target) ** 2).mean(1)) * 1000
                np.savez_compressed(
                    root / f"{split}-{mode}.npz", voltage_v=volts, fields=fields, spread_mv=spread
                )
                if split == "calibration":
                    gates[mode] = calibrate(spread, error)
                    manifest["calibration"][mode] = gates[mode].model_dump()
                    continue
                for i, case in enumerate(inputs):
                    spec = request(case).model_copy(update={"mode": mode})
                    u = uncertainty(spec, spread[i], gates[mode])
                    rows.append(
                        dict(
                            mode=mode,
                            index=i,
                            soc=case.soc,
                            temperature_c=case.temperature_c,
                            sign=case.sign,
                            profile=case.profile,
                            spread_mv=spread[i],
                            accepted=not u.rejections(spec),
                            indicator_mv=u.error_indicator_mv,
                            rmse_mv=error[i],
                            baseline_mv=1000 * np.sqrt(np.mean((baseline[i] - target[i]) ** 2)),
                            field_rmse=np.sqrt(((fields[i] - high[i]) ** 2).mean((0, 2))).tolist(),
                            baseline_field_rmse=np.sqrt(
                                ((low[i] - high[i]) ** 2).mean((0, 2))
                            ).tolist(),
                        )
                    )
            if split == "calibration":
                (root / "conditions.json").write_text(
                    json.dumps(manifest, indent=2, allow_nan=False) + "\n"
                )
    (root / "results.json").write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.root, args.workers)
