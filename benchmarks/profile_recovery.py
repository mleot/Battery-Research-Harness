"""Compare fixed-profile emulators against an existing SPMe pilot and fresh direct fits."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np

from battery.domain.provenance import AnalysisProvenance, ArtifactRef
from battery.ml.datasets import Trajectories
from battery.ml.pilot import PilotSpec, Recovery, protocol
from battery.ml.profile import ProfileSpec, correct_offset, fit_profile
from battery.ml.recovery import RecoverySpec
from battery.ml.recovery_metrics import (
    MatchedScores,
    choose_basis,
    forward_error,
    meets_target,
    score,
)
from battery.simulation.inference import fit_parameters
from battery.tools.prediction import load_operator, read_verified
from benchmarks.recovery_reference import ReferenceProfile, source_digest


def _profile(
    root: Path, record: dict, ref: ReferenceProfile, bases: tuple[str, ...]
) -> tuple[dict, list]:
    spec = ref.spec
    op = load_operator(root, ArtifactRef.model_validate(record["models"]["B"]))
    manifest = op.manifest
    if (
        manifest.reference != ref.reference
        or op.artifact.spec.jacobian_weight != spec.pilot.jacobian_weight
    ):
        raise ValueError("pilot and SPMe reference are incompatible")
    with np.load(BytesIO(read_verified(root, manifest.samples)), allow_pickle=False) as archive:
        data = Trajectories(**archive)
    previous = {tuple(q) for q in data.q}
    bound = spec.pilot.fit.log_bound
    previous.update(
        map(
            tuple,
            np.random.default_rng(20261215).uniform(-bound, bound, (spec.pilot.test_count, 4)),
        )
    )
    if spec.stage == "confirmation":
        previous.update(map(tuple, RecoverySpec(stage="development").parameters()))
    if any(draw.truth in previous for draw in ref.draws):
        raise ValueError("evaluation overlaps an earlier draw")
    np.testing.assert_array_equal([d.truth for d in ref.draws], spec.parameters())
    nominal = np.asarray(ref.nominal_v)
    baseline = op.response(ref.simulation.experiment)
    responses = {"B": baseline, "corrected": correct_offset(baseline, nominal)}
    configs = {}
    for basis in bases:
        model = fit_profile(
            data,
            manifest,
            ref.simulation,
            nominal,
            np.asarray(ref.nominal_jacobian_v),
            ProfileSpec(basis=basis, log_bound=bound),
        )
        responses[basis] = model.response
        configs[basis] = dict(
            settings=model.spec.model_dump(),
            rows=list(model.rows),
            coefficients_sha256=sha256(model.coefficients_v.tobytes()).hexdigest(),
        )
    rows = []
    metrics = {m: [] for m in responses}
    omitted = []
    for idx, draw in enumerate(ref.draws):
        if draw.resolution.diagnostics:
            omitted.append(idx)
            continue
        v = np.asarray(draw.voltage_v)
        for name, response in responses.items():
            metrics[name].append(
                forward_error(response, np.asarray(draw.truth), v, np.asarray(draw.jacobian_v))
            )
        for (noise, obs), direct in zip(spec.observations(idx, v), draw.fits, strict=True):
            fits = {
                k: fit_parameters(response, obs, ref.reference, spec.pilot.fit)
                for k, response in responses.items()
            }
            fits["SPMe"] = direct
            rows.append(Recovery(row=idx, noise_sd_v=noise, truth=draw.truth, fits=fits))
    scores = score(rows)
    summary = dict(
        protocol=ref.simulation.experiment.protocol_id,
        models=configs,
        omitted=omitted,
        scores=scores.model_dump(),
        by_noise={
            str(noise): score([r for r in rows if r.noise_sd_v == noise]).model_dump()
            for noise in (0.0, spec.pilot.fit.sensitivity.noise_sd_v)
        },
        forward={
            m: dict(
                median_rmse_v=median(x.voltage_rmse_v for x in values),
                median_relative_jacobian_error=median(x.jacobian_relative_error for x in values),
            )
            for m, values in metrics.items()
            if values
        },
    )
    return summary, [r.model_dump() for r in rows]


def compare_profiles(root: Path, output: Path, stage: str) -> dict:
    raw = (root / "report.json").read_bytes()
    report = json.loads(raw)
    source = sha256(raw).hexdigest()
    provenance = AnalysisProvenance.model_validate_json(
        read_verified(root, ArtifactRef.model_validate(report["provenance"]))
    )
    if PilotSpec.model_validate(provenance.resolved_config) != PilotSpec():
        raise ValueError("this experiment requires the original pilot settings")
    repo = Path(__file__).resolve().parents[1]
    files = (
        *repo.joinpath("battery").rglob("*.py"),
        Path(__file__).resolve(),
        repo / "benchmarks/recovery_reference.py",
    )
    digest = source_digest(files)
    spec = RecoverySpec(stage=stage)
    directory = output / stage
    bases = ("quartic", "tanh")
    selection = None
    if stage == "confirmation":
        dev = (output / "development" / "summary.json").read_bytes()
        selection = json.loads(dev)
        if (
            selection["source_sha256"] != digest
            or selection["pilot_sha256"] != source
            or selection["stage"] != "development"
        ):
            raise ValueError("development selection differs from current code or pilot")
        bases = (selection["selected"],)
    results = {}
    for family, direction in (("pulse", "pulse-to-wave"), ("wave", "wave-to-pulse")):
        raw = (directory / f"{family}.json").read_bytes()
        ref = ReferenceProfile.model_validate_json(raw)
        if ref.spec != spec or ref.simulation != protocol(family, 0.95):
            raise ValueError("unexpected observation profile or stage")
        result, fits = _profile(root, report["directions"][direction], ref, bases)
        if (
            selection
            and result["models"][bases[0]] != selection["profiles"][family]["models"][bases[0]]
        ):
            raise ValueError("candidate changed after development")
        result["reference_sha256"] = sha256(raw).hexdigest()
        (directory / f"{family}-fits.json").write_text(json.dumps(fits, allow_nan=False))
        results[family] = result
    scores = [MatchedScores.model_validate(p["scores"]) for p in results.values()]
    chosen = choose_basis(scores) if stage == "development" else bases[0]
    summary = dict(
        stage=stage,
        seed=spec.seed,
        source_sha256=digest,
        pilot_sha256=source,
        selected=chosen,
        profiles=results,
        meets_diagnostic_target=all(
            meets_target(s, chosen, spec.pilot.target_improvement) for s in scores
        ),
    )
    if selection:
        summary["selection_sha256"] = sha256(dev).hexdigest()
    (directory / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("development", "confirmation"))
    args = parser.parse_args()
    result = compare_profiles(args.pilot, args.output, args.stage)
    print(result["stage"], result["selected"], result["meets_diagnostic_target"])
    for profile in result["profiles"].values():
        print(profile["protocol"], profile["scores"])
