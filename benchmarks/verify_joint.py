"""Verify synthetic splits, replay frozen heads and rescore the recorded inverse fits."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.joint_design import SPATIAL, TEST_IDS, TRAIN_IDS
from battery.ml.joint_metrics import METHODS, predict, region_errors, summarize
from battery.ml.joint_network import ARMS, DAMPING_V, FIELD_WEIGHT_MV, SHIFT_WEIGHT_MV
from battery.ml.pilot import Recovery
from battery.ml.state_design import StateStudy
from battery.ml.state_metrics import noise_diagnostic
from benchmarks.joint_data import SPEC
from benchmarks.joint_evaluate import load_models
from benchmarks.recovery_reference import source_digest
from benchmarks.state_fit import digest


def check_fit(row: Recovery) -> None:
    if row.noise_sd_v != SPEC.fit.sensitivity.noise_sd_v or set(row.fits) != set(METHODS):
        raise ValueError("unexpected noise or method")
    for fit in row.fits.values():
        if tuple(a.start for a in fit.attempts) != SPEC.fit.starts:
            raise ValueError("wrong starting points")
        successes = [a for a in fit.attempts if a.failure is None]
        if bool(successes) != bool(fit.estimates):
            raise ValueError("inconsistent fit status")
        if successes:
            best = min(successes, key=lambda a: a.rmse_v)
            np.testing.assert_array_equal([e.log_ratio for e in fit.estimates], best.solution)


def verify(directory: Path) -> dict:
    models = load_models(directory)
    with np.load(directory / "weights.npz", allow_pickle=False) as data:
        training = json.loads(str(data["metadata"]))
    with np.load(directory / "train.npz", allow_pickle=False) as data:
        train = data["q"]
    with np.load(directory / "test.npz", allow_pickle=False) as data:
        test = dict(data)
    for q, ids in ((train, TRAIN_IDS), (test["q"], TEST_IDS)):
        np.testing.assert_array_equal(q, np.concatenate([SPEC.parameters(p) for p in ids]))
    if set(map(tuple, train)).intersection(map(tuple, test["q"])):
        raise ValueError("overlapping parameter splits")
    v, profiles = predict(models, test["x"], test["low_mol_m3"])
    hashes = {
        k: digest(directory / k) for k in ("train.npz", "test.npz", "weights.npz", "design.json")
    }
    fitted = {}
    if (directory / "fitted.npz").is_file():
        hashes["fitted.npz"] = digest(directory / "fitted.npz")
        with np.load(directory / "fitted.npz", allow_pickle=False) as data:
            fitted = dict(data)
    rows = []
    voltage = {k: [] for k in METHODS}
    jac = {k: [] for k in METHODS}
    for i, q in enumerate(test["q"]):
        path = directory / f"row-{i:02d}.json"
        hashes[path.name] = digest(path)
        item = json.loads(path.read_text())
        if item["test"] != hashes["test.npz"] or item["weights"] != hashes["weights.npz"]:
            raise ValueError("inconsistent evaluation inputs")
        row = Recovery.model_validate(item["recovery"])
        if row.row != i or not np.array_equal(q, row.truth):
            raise ValueError("wrong draw")
        check_fit(row)
        if fitted:
            joint = row.fits["joint"]
            np.testing.assert_array_equal(fitted["q"][i], [e.log_ratio for e in joint.estimates])
            replay = np.sqrt(np.mean((fitted["voltage"][i] - item["obs_v"]) ** 2))
            np.testing.assert_allclose(
                replay, min(a.rmse_v for a in joint.attempts if not a.failure), atol=2e-6, rtol=0
            )
        np.testing.assert_array_equal(item["obs_v"], SPEC.observation(i, test["target_v"][i]))
        for k in METHODS:
            voltage[k].append(item["predicted_v"][k])
            jac[k].append(item["jacobian_v"][k])
            if k in ARMS:
                np.testing.assert_allclose(voltage[k][-1], v[k][i], rtol=0, atol=2e-6)
        rows.append(row)
    results = {}
    noise_seed = 41608
    rng = np.random.default_rng(noise_seed)
    for family in ("stairs", "chirp"):
        idx = [
            n * SPEC.test_draws + i
            for n, p in enumerate(TEST_IDS)
            if p[0] == family
            for i in range(SPEC.test_draws)
        ]
        target = test["target_v"][idx]
        predictions = {k: np.asarray(a)[idx] for k, a in voltage.items()}
        gradients = {k: np.asarray(a)[idx] for k, a in jac.items()}
        scores = summarize(
            [rows[i] for i in idx],
            SPEC,
            target_v=target,
            voltages=predictions,
            high_j=test["high_j"][idx],
            low_j=test["low_j"][idx],
            jacobians=gradients,
            high_mol_m3=test["high_mol_m3"][idx],
            fields={k: a[idx] for k, a in profiles.items()},
        )
        results[family] = scores.model_dump(mode="json")
        if fitted:
            results[family]["at_joint_fit_rmse_mol_m3"] = {
                name: region_errors(fitted[name][idx], test["high_mol_m3"][idx]).tolist()
                for name in ("low", "joint")
            }
        # The earlier paired diagnostic calls its baseline "masked" and candidate "state".
        # Here both see SPMe states. Record the actual arm names in the evidence.
        mapping = {"masked": "voltage", "state": "joint"}
        diagnostic = noise_diagnostic(
            target,
            {k: predictions[a] for k, a in mapping.items()},
            {k: gradients[a] for k, a in mapping.items()},
            rng.normal(0, SPEC.fit.sensitivity.noise_sd_v, (*target.shape, 1000)),
            StateStudy(improvement=SPEC.improvement),
        )
        results[family]["linearized_noise"] = dict(
            draws=diagnostic.noise_draws,
            joint_win_fraction=diagnostic.state_win_fraction,
            joint_gain_at_least_10pct=diagnostic.state_gate_fraction,
            change_quantiles=diagnostic.paired_change_quantiles,
            clean_medians={a: diagnostic.clean_medians[k] for k, a in mapping.items()},
        )
    root = Path(__file__).resolve().parents[1]
    sources = (
        *root.joinpath("battery/simulation").glob("*.py"),
        *root.joinpath("battery/ml").glob("*.py"),
        *root.joinpath("benchmarks").glob("joint_*.py"),
        Path(__file__).resolve(),
    )
    return dict(
        settings=SPEC.model_dump(mode="json"),
        training=training,
        fields=SPATIAL,
        noise_seed=noise_seed,
        damping_v=DAMPING_V,
        field_weight_mv=FIELD_WEIGHT_MV,
        shift_weight_mv=SHIFT_WEIGHT_MV,
        replay_source_sha256=source_digest(sources),
        sha256=hashes,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(args.directory), indent=2, allow_nan=False)
    if args.compare and json.loads(report) != json.loads(args.compare.read_text()):
        raise ValueError("report differs from recorded evidence")
    print(report)
