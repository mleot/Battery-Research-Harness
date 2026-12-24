"""Reciprocal recovery at fixed diffusivities with independent noisy DFN observations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from battery.ml.adaptive import PredictionSpec, estimate, predict
from battery.ml.pilot import protocol
from battery.ml.radii import RadiusSpec, recover_radii
from battery.tools.ensemble import load_ensemble


def profile(family: str, mode: str) -> PredictionSpec:
    return PredictionSpec(
        initial_soc=0.75, mode=mode, current_a=protocol(family, 0.24).experiment.current_a
    )


def run_case(index: int) -> dict:
    source, target = ("pulse", "wave") if index < 8 else ("wave", "pulse")
    rng = np.random.default_rng([95263, index])
    truth = (0.0, 0.0, *rng.uniform(-0.20, 0.20, 2))

    def reference(family: str) -> np.ndarray:
        return estimate(
            profile(family, "dfn").model_copy(update={"log_ratios": truth}), "dfn"
        ).voltage_v

    y = reference(source) + rng.normal(0, 0.00025, 81)
    held = reference(target)
    row = dict(index=index, source=source, target=target, truth=truth)
    for mode in ("spme", "solid"):
        spec = RadiusSpec(profile=profile(source, mode), observations_v=y)
        members = ()
        gate = None
        if mode == "solid":
            manifest, members = load_ensemble(mode)
            gate = manifest.calibration[mode]
        result = recover_radii(spec, members, gate)
        record = result.model_dump(mode="json")
        if result.fit and result.fit.estimates:
            ratios = tuple(e.log_ratio for e in result.fit.estimates)
            request = profile(target, result.used).model_copy(
                update={"log_ratios": (0.0, 0.0, *ratios)}
            )
            test = predict(request, members, gate)
            record.update(
                absolute_log_errors=np.abs(np.asarray(truth[2:]) - ratios).tolist(),
                transfer_used=test.used,
                transfer_rmse_mv=float(1000 * np.sqrt(np.mean((held - test.voltage_v) ** 2))),
            )
        row[mode] = record
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.root.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(run_case, range(16)):
            print(row["index"], row["solid"]["used"], flush=True)
            (args.root / f"case-{row['index']}.json").write_text(
                json.dumps(row, allow_nan=False) + "\n"
            )
