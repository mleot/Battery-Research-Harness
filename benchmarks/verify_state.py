"""Replay frozen ensembles and reconstruct decisions from the saved inverse attempts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from battery.ml.pilot import Recovery
from battery.ml.state_design import TEST
from battery.ml.state_metrics import METHODS, summarize_family
from benchmarks.recovery_reference import source_digest
from benchmarks.state_data import STUDY, TEST_IDS
from benchmarks.state_evaluate import CONTROL, load_models
from benchmarks.state_fit import digest


def verify(directory: Path) -> dict:
    models = load_models(directory)
    paths = ["weights.npz", "design.json", "test.npz", "train.npz"] + [
        f"{f}-{i}.json" for f, i in TEST_IDS
    ]
    hashes = {k: digest(directory / k) for k in paths}
    with np.load(directory / "weights.npz", allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
    with np.load(directory / "test.npz", allow_pickle=False) as test:
        target, raw, x, q = (test[k] for k in ("dfn_v", "spme_v", "features", "q"))
    with torch.no_grad():
        predictions = {
            arm: raw[None]
            + 0.001 * torch.stack([net(torch.from_numpy(x)) for net in ensemble]).numpy()
            for arm, ensemble in models.items()
        }
    results = {}
    for family in TEST:
        rows = []
        supported = []
        predicted = {k: [] for k in METHODS}
        for index in (0, 1):
            group = json.loads((directory / f"{family}-{index}.json").read_text())
            if (
                group["weights"] != hashes["weights.npz"]
                or group["test"] != hashes["test.npz"]
                or len(group["rows"]) != STUDY.test_draws
            ):
                raise ValueError("evaluation artifacts do not match")
            for i, entry in enumerate(group["rows"]):
                r = Recovery.model_validate(entry["recovery"])
                row = TEST_IDS.index((family, index)) * STUDY.test_draws + i
                if (
                    r.row != row
                    or not np.array_equal(r.truth, q[row])
                    or not np.array_equal(q[row], STUDY.parameters(family, index)[i])
                ):
                    raise ValueError("unexpected observation")
                rng = np.random.default_rng([STUDY.seed, 3, row])
                sd = CONTROL.fit.sensitivity.noise_sd_v
                np.testing.assert_array_equal(
                    entry["observation_v"], target[row] + rng.normal(0, sd, target[row].shape)
                )
                if r.noise_sd_v != sd or any(
                    tuple(a.start for a in fit.attempts) != CONTROL.fit.starts
                    for fit in r.fits.values()
                ):
                    raise ValueError("unexpected noise or starting points")
                for k in METHODS:
                    v = entry["predicted_v"][k]
                    if k != "tangent":
                        expected = raw[row] if k == "raw" else predictions[k][:, row].mean(0)
                        # Sensitivity and voltage-only solves take slightly different integration steps.
                        np.testing.assert_allclose(v, expected, rtol=0, atol=2e-6)
                    predicted[k].append(v)
                rows.append(r)
                supported.append(min(entry["minima"]) >= 1 / CONTROL.fit.sensitivity.max_log_sd)
        indices = [r.row for r in rows]
        truth = target[indices]
        summary = summarize_family(
            rows, supported, truth, {k: np.asarray(v) for k, v in predicted.items()}, STUDY
        )
        results[family] = summary.model_dump(mode="json")
        results[family]["individual_seed_rmse_mv"] = {
            k: (
                1000 * np.median(np.sqrt(np.mean((v[:, indices] - truth) ** 2, axis=-1)), axis=1)
            ).tolist()
            for k, v in predictions.items()
        }
    root = Path(__file__).resolve().parents[1]
    paths = (
        *root.joinpath("battery/simulation").glob("*.py"),
        *root.joinpath("battery/ml").glob("state_*.py"),
        *root.joinpath("benchmarks").glob("state_*.py"),
        root / "battery/ml/recovery_metrics.py",
        root / "battery/ml/discrepancy.py",
        root / "battery/ml/discrepancy_design.py",
        root / "battery/ml/pilot.py",
        Path(__file__).resolve(),
    )
    return dict(
        replay_source_sha256=source_digest(paths),
        settings=STUDY.model_dump(),
        fit=CONTROL.fit.model_dump(mode="json"),
        training=meta,
        sha256=hashes,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    report = verify(args.directory)
    if args.compare and json.loads(args.compare.read_text()) != report:
        raise ValueError("study differs from recorded evidence")
    print(json.dumps(report, indent=2, allow_nan=False))
