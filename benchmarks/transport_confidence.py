"""Select, independently calibrate and evaluate the packaged SPMe ensembles on CPU."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from battery.ml.adaptive import TRANSPORT
from battery.ml.confidence_study import Profile, compare, drives, stress_drives
from battery.ml.transport_confidence import (
    BUDGET_MV,
    TARGET,
    Policy,
    conformal_gate,
    select,
    summarize,
    support_rejection,
)
from battery.tools.citations import citation_records
from battery.tools.ensemble import TRANSPORT_SHA256, load_transport

SPLITS = {
    "validation": (81011, 32),
    "calibration": (81012, 79),
    "test": (81013, 64),
    "stress": (81014, 32),
}


def run(root: Path) -> None:
    root.mkdir(parents=True)
    seen = set()
    splits = {}

    def draw(name: str) -> list[Profile]:
        seed, count = SPLITS[name]
        rows = stress_drives(seed, count) if name == "stress" else drives(seed, count)
        h = sha256()
        for row in rows:
            key = row.current_a.astype("<f8").tobytes()
            if key in seen:
                raise ValueError("repeated current profile")
            seen.add(key)
            h.update(key)
            h.update(np.array([row.initial_soc, row.temperature_c], dtype="<f8").tobytes())
        splits[name] = dict(seed=seed, count=count, inputs_sha256=h.hexdigest())
        print(name, count, flush=True)
        return rows

    packaged = {mode: load_transport(mode) for mode in TRANSPORT}
    raw = compare(draw("validation"), {k: v[0] for k, v in packaged.items()})
    validation = {k: s.pooled() for k, s in raw.items()}
    selected = select(validation)
    frozen = {k: v[0] for k, v in packaged.items() if k in selected.values()}
    calibration = compare(draw("calibration"), frozen)
    policy = Policy(
        weights_sha256=TRANSPORT_SHA256,
        validation_sha256=splits["validation"]["inputs_sha256"],
        calibration_sha256=splits["calibration"]["inputs_sha256"],
        validation=validation,
        selected=selected,
        gates={k: conformal_gate(s.spread_mv, s.voltage_rmse_mv) for k, s in calibration.items()},
    )
    path = root / "transport-confidence.json"
    path.write_text(policy.model_dump_json(indent=2) + "\n")

    # Policy file is frozen before any test draws, predictions or labels exist.
    def evaluate(profiles: list[Profile]) -> dict:
        test = compare(profiles, frozen)
        reasons = [
            support_rejection(row.current_a, row.initial_soc, row.temperature_c) for row in profiles
        ]
        supported = np.array([reason is None for reason in reasons])
        results = {}
        for mode, scores in test.items():
            previous = packaged[mode][1]
            gates = (
                ("original", previous, False),
                ("original_with_budget", previous, True),
                ("calibrated", policy.gates[mode], True),
            )
            metrics = {}
            for family in ("all", "switching", "chirp"):
                mask = np.array([family in ("all", row.family) for row in profiles])
                metrics[family] = {
                    key: summarize(
                        scores.spread_mv[mask], scores.voltage_rmse_mv[mask], gate, budget
                    )
                    for key, gate, budget in gates
                }
                metrics[family]["calibrated_with_support"] = summarize(
                    scores.spread_mv[mask],
                    scores.voltage_rmse_mv[mask],
                    policy.gates[mode],
                    True,
                    supported[mask],
                )
            results[mode] = dict(
                original_gate=previous.model_dump(),
                raw=scores.pooled().model_dump(),
                metrics=metrics,
                voltage_rmse_mv=scores.voltage_rmse_mv.tolist(),
                spread_mv=scores.spread_mv.tolist(),
            )
        return dict(
            families=[row.family for row in profiles], support_rejections=reasons, results=results
        )

    test = evaluate(draw("test"))
    stress = evaluate(draw("stress"))
    report = dict(
        citations=citation_records("transport-confidence"),
        pybamm=version("pybamm"),
        numpy=version("numpy"),
        policy=policy.model_dump(),
        policy_sha256=sha256(path.read_bytes()).hexdigest(),
        splits=splits,
        test=test,
        stress=stress,
        calibration={
            k: dict(spread_mv=s.spread_mv.tolist(), voltage_rmse_mv=s.voltage_rmse_mv.tolist())
            for k, s in calibration.items()
        },
        voltage_budget_mv=BUDGET_MV,
        target_coverage=TARGET,
    )
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
