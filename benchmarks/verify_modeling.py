"""Verify a completed local pilot and summarize evidence without solving or training."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np

from battery.domain.provenance import AnalysisProvenance, ArtifactRef, canonical_config_sha256
from battery.ml.datasets import Trajectories, fit_preprocessing
from battery.ml.pilot import PilotSpec, Recovery, ScreenReport, compare
from battery.ml.training import evaluate
from battery.simulation.models import ModelOptionCatalog
from battery.tools.prediction import load_operator, read_verified


def _read(root: Path, metadata: dict) -> bytes:
    return read_verified(root, ArtifactRef.model_validate(metadata))


def _verify_direction(root: Path, direction: dict, spec: PilotSpec) -> dict:
    rows = tuple(
        Recovery.model_validate({k: v for k, v in r.items() if k != "absolute_log_errors"})
        for r in direction["recoveries"]
    )
    result = compare(rows, spec)
    if result.model_dump() != direction["comparison"]:
        raise ValueError("recovery scores differ from the recorded fits")
    sigma = spec.fit.sensitivity.noise_sd_v
    summary = {
        "comparison": result.model_dump(),
        "generation": direction["generation"],
        "methods": {},
    }
    with np.load(BytesIO(_read(root, direction["predictions"])), allow_pickle=False) as archive:
        predictions = dict(archive)
    if set(direction["models"]) != {"A", "B"}:
        raise ValueError("expected both models")
    dataset_ref = None
    for method, metadata in direction["models"].items():
        op = load_operator(root, ArtifactRef.model_validate(metadata))
        manifest = op.manifest
        if dataset_ref is not None and dataset_ref != op.artifact.dataset_manifest:
            raise ValueError("models were trained on different manifests")
        dataset_ref = op.artifact.dataset_manifest
        expected_config = spec.training(
            manifest.split, len(manifest.simulations[0].experiment.time_s)
        )[int(method == "B")]
        if expected_config != op.artifact.spec:
            raise ValueError("training settings differ from pilot")
        expected_rows = [
            (i, noise)
            for i in manifest.split.test
            if not direction["held_out_screens"][str(i)]["diagnostics"]
            for noise in (0.0, sigma)
        ]
        if [(r.row, r.noise_sd_v) for r in rows] != expected_rows:
            raise ValueError("missing or misaligned paired observations")
        with np.load(BytesIO(read_verified(root, manifest.samples)), allow_pickle=False) as archive:
            data = Trajectories(**archive)
        data.validate_manifest(manifest)
        if fit_preprocessing(data, manifest.split) != op.artifact.preprocessing:
            raise ValueError("training normalization mismatch")
        for index, row in enumerate(manifest.split.test):
            program = manifest.simulations[data.program[row]].experiment
            v, j = op.response(program)(data.q[row])
            np.testing.assert_allclose(v, predictions[method + "_voltage_v"][index], atol=1e-10)
            np.testing.assert_allclose(j, predictions[method + "_jacobian_v"][index], atol=1e-10)
            metrics = evaluate(op.model, data, row, sigma)
            for key, value in metrics.model_dump().items():
                if key != "forward_s":
                    np.testing.assert_allclose(
                        value, direction["metrics"][method][index][key], atol=1e-10
                    )
        rng = np.random.default_rng(spec.seed + 1)
        for i, r in enumerate(rows):
            np.testing.assert_array_equal(r.truth, data.q[r.row])
            obs = data.voltage_v[r.row] + rng.normal(0, r.noise_sd_v, len(data.time_s))
            np.testing.assert_allclose(obs, predictions["observations_v"][i], rtol=0, atol=1e-12)
        summary["methods"][method] = dict(
            training_s=op.artifact.elapsed_s,
            median_metrics={
                k: median(x[k] for x in direction["metrics"][method])
                for k in direction["metrics"][method][0]
            },
        )
    summary["methods"]["SPMe"] = {}
    for method, values in summary["methods"].items():
        values["inverse_total_s"] = sum(r.fits[method].elapsed_s for r in rows)
        values["errors_by_noise_v"] = {}
        for noise in (0.0, sigma):
            group = [
                r
                for r in rows
                if r.noise_sd_v == noise and all(f.estimates for f in r.fits.values())
            ]
            errors = [r.errors(method) for r in group]
            if errors:
                values["errors_by_noise_v"][str(noise)] = {
                    "median": float(np.median(errors)),
                    "per_coordinate_median": np.median(errors, axis=0).tolist(),
                }
    return summary


def verify(root: Path) -> dict:
    raw = (root / "report.json").read_bytes()
    report = json.loads(raw)
    provenance = AnalysisProvenance.model_validate_json(_read(root, report["provenance"]))
    if canonical_config_sha256(report["environment"]) != provenance.environment_sha256:
        raise ValueError("environment mismatch")
    ModelOptionCatalog.model_validate_json(_read(root, report["catalog"]))
    spec = PilotSpec.model_validate(provenance.resolved_config)
    screens = {}
    for family, ref in report["screens"].items():
        r = ScreenReport.model_validate_json(_read(root, ref))
        screens[family] = dict(
            eligible=r.eligible,
            minimum_singular_value=min(s.singular_values[-1] for s in r.screens),
            derivative_relative_errors=r.derivative_errors,
        )
    if set(screens) != {"pulse", "wave"} or report["eligible"] != all(
        s["eligible"] for s in screens.values()
    ):
        raise ValueError("inconsistent eligibility")
    directions = {
        name: _verify_direction(root, d, spec) for name, d in report["directions"].items()
    }
    expected = None
    if report["eligible"] and not report["screen_only"]:
        if set(directions) != {"pulse-to-wave", "wave-to-pulse"}:
            raise ValueError("incomplete transfer comparison")
        expected = all(
            d["comparison"]["passed"]
            and not any(s["diagnostics"] for s in d["held_out_screens"].values())
            for d in report["directions"].values()
        )
    if expected != report["passed"]:
        raise ValueError("inconsistent decision")
    return dict(
        report_sha256=sha256(raw).hexdigest(),
        provenance=provenance.model_dump(mode="json"),
        environment=report["environment"],
        screens=screens,
        directions=directions,
        passed=expected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2, allow_nan=False))
