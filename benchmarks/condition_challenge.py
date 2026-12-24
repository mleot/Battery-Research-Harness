"""Separate constant-current extrapolation challenge for the shipped predictor."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from battery.ml.adaptive import estimate, uncertainty
from battery.tools.cell import PredictionRequest, predict_cell
from battery.tools.ensemble import load_ensemble


def run(case: tuple[float, float, float]) -> list[dict]:
    soc, temp, amps = case
    spec = PredictionRequest(initial_soc=soc, temperature_c=temp, current_a=(amps,) * 81)
    target = estimate(spec, "dfn").voltage_v

    def error(v: np.ndarray) -> float:
        return float(1000 * np.sqrt(np.mean((v - target) ** 2)))

    baseline = estimate(spec, "spme").voltage_v
    rows = []
    for mode in ("corrected", "coupled"):
        manifest, members = load_ensemble(mode)
        req = spec.model_copy(update={"mode": mode})
        output = predict_cell(req).prediction
        if (
            output is None
            or output.used != "spme"
            or output.fallback_reasons != ("outside_rms_current",)
            or not np.allclose(output.voltage_v, baseline, rtol=0, atol=1e-8)
        ):
            raise ValueError("unexpected fallback")
        raw = estimate(req, mode, members)
        risk = uncertainty(req, raw.spread_mv, manifest.calibration[mode])
        rows.append(
            dict(
                mode=mode,
                current_a=amps,
                soc=soc,
                temperature_c=temp,
                spme_mv=error(baseline),
                candidate_mv=error(raw.voltage_v),
                spread_reject=bool(risk.rejections(req)),
                used=output.used,
            )
        )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        batches = pool.map(
            run, product((0.4, 0.75), (10.0, 25.0, 40.0), (-0.01, 0.01, -1.45, 1.45))
        )
        print(json.dumps([row for batch in batches for row in batch], allow_nan=False, indent=2))
