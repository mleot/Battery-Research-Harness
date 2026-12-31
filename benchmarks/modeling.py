"""Reproducible CPU pilot. Run with python -m benchmarks.modeling OUTPUT."""

import argparse
import json
import platform
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from battery.data.adapters.parquet import LocalArtifactStore
from battery.domain.base import DomainModel
from battery.domain.provenance import (
    AnalysisProvenance,
    ArtifactRef,
    canonical_config_sha256,
    serialize_resolved_config,
)
from battery.ml.datasets import Family, MLDatasetManifest
from battery.ml.pilot import PilotSpec, Recovery, compare, generate, protocol, screen_protocol
from battery.ml.training import ModelArtifact, evaluate, surrogate_response, train
from battery.simulation.inference import fit_parameters
from battery.simulation.models import model_catalog
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import screen
from battery.simulation.solver import Simulator
from battery.tools.citations import citation_records


def _record(store: LocalArtifactStore, name: str, record: DomainModel) -> ArtifactRef:
    return store.write_bytes(
        artifact_id=name,
        media_type="application/json",
        data=record.model_dump_json(indent=2).encode(),
        schema_version=f"{type(record).__name__}.v1",
    )


def _arrays(store: LocalArtifactStore, name: str, arrays: dict[str, np.ndarray]) -> ArtifactRef:
    buf = BytesIO()
    np.savez_compressed(buf, **arrays)
    return store.write_bytes(
        artifact_id=name,
        media_type="application/x-npz",
        data=buf.getvalue(),
        schema_version=f"{name}.v1",
    )


def _transfer(store: LocalArtifactStore, family: Family, sim: Simulator, spec: PilotSpec) -> dict:
    data, split, programs, cost = generate(family, sim, spec)
    direction = f"{family}-to-{sim.spec.experiment.protocol_id}"
    manifest = MLDatasetManifest(
        dataset_id=direction,
        simulations=programs,
        reference=sim.reference,
        split=split,
        samples=_arrays(store, direction, vars(data)),
    )
    data.validate_manifest(manifest)
    dataset = _record(store, direction + "-manifest", manifest)
    held_out = {row: screen(data.jacobian_v[row], spec.fit.sensitivity) for row in split.test}
    responses = {"SPMe": sim.response}
    models = {}
    metrics = {}
    predictions = {}
    sigma = spec.fit.sensitivity.noise_sd_v
    for method, config in zip(("A", "B"), spec.training(split, len(data.time_s)), strict=True):
        run = train(data, split, config)
        name = f"{direction}-{method}"
        weights = _arrays(
            store, name + "-weights", {k: v.numpy() for k, v in run.model.state_dict().items()}
        )
        artifact = ModelArtifact(
            training_id=name,
            dataset_manifest=dataset,
            spec=config,
            preprocessing=run.model.scale,
            weights=weights,
            elapsed_s=run.elapsed_s,
            final_loss=run.final_loss,
        )
        models[method] = _record(store, name, artifact).model_dump(mode="json")
        metrics[method] = [evaluate(run.model, data, row, sigma).model_dump() for row in split.test]
        responses[method] = surrogate_response(
            run.model, np.asarray(sim.spec.experiment.current_a), sim.time_s
        )
        values = [responses[method](data.q[row]) for row in split.test]
        predictions[method + "_voltage_v"] = np.stack([v for v, j in values])
        predictions[method + "_jacobian_v"] = np.stack([j for v, j in values])
    rng = np.random.default_rng(spec.seed + 1)
    rows = []
    observations = []
    for row in split.test:
        if held_out[row].diagnostics:
            continue
        for noise in (0.0, sigma):
            observed = data.voltage_v[row] + rng.normal(0, noise, len(data.time_s))
            observations.append(observed)
            fits = {
                key: fit_parameters(response, observed, sim.reference, spec.fit)
                for key, response in responses.items()
            }
            rows.append(Recovery(row=row, noise_sd_v=noise, truth=data.q[row], fits=fits))
        print(direction, "evaluated", len(rows) // 2, "of", len(split.test), flush=True)
    predictions["observations_v"] = np.stack(observations)
    arrays = _arrays(store, direction + "-predictions", predictions)
    return dict(
        generation=cost.model_dump(),
        held_out_screens={str(row): s.model_dump() for row, s in held_out.items()},
        by_noise={
            str(sigma_v): compare(
                tuple(r for r in rows if r.noise_sd_v == sigma_v), spec
            ).model_dump()
            for sigma_v in (0.0, sigma)
        },
        models=models,
        predictions=arrays.model_dump(),
        metrics=metrics,
        recoveries=[
            r.model_dump() | {"absolute_log_errors": {k: r.errors(k) for k in r.fits}} for r in rows
        ],
        comparison=compare(tuple(rows), spec).model_dump(),
    )


def run_pilot(output: Path, spec: PilotSpec, *, screen_only: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    store = LocalArtifactStore(output)
    config, digest = serialize_resolved_config(spec)
    environment = {
        p: version(p) for p in ("numpy", "scipy", "pybamm", "pybammsolvers", "torch", "casadi")
    }
    environment.update(python=platform.python_version(), machine=platform.machine())
    root = Path(__file__).resolve().parents[1]
    source = sha256()
    for path in sorted([*root.joinpath("battery").rglob("*.py"), Path(__file__).resolve()]):
        source.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    provenance = AnalysisProvenance(
        analysis_id=uuid4().hex,
        method_name="spme-transfer",
        method_version=spec.method_version,
        code_revision="sha256:" + source.hexdigest(),
        resolved_config=config,
        resolved_config_sha256=digest,
        environment_sha256=canonical_config_sha256(environment),
        executed_at=datetime.now(UTC),
        random_seed=spec.seed,
    )
    provenance_ref = _record(store, "provenance", provenance)
    catalog_ref = _record(store, "catalog", model_catalog())
    sims = {family: Simulator(protocol(family), COORDINATES) for family in ("pulse", "wave")}
    screens = {f: screen_protocol(sim, spec) for f, sim in sims.items()}
    report = dict(
        citations=citation_records("chen2020"),
        environment=environment,
        provenance=provenance_ref.model_dump(),
        catalog=catalog_ref.model_dump(),
        screen_only=screen_only,
        screens={f: _record(store, f + "-screen", r).model_dump() for f, r in screens.items()},
        eligible=all(r.eligible for r in screens.values()),
        directions={},
        passed=None,
    )
    if report["eligible"] and not screen_only:
        for train_family, test_family in (("pulse", "wave"), ("wave", "pulse")):
            results = _transfer(store, train_family, sims[test_family], spec)
            report["directions"][f"{train_family}-to-{test_family}"] = results
            print(results["comparison"], flush=True)
        report["passed"] = all(
            d["comparison"]["passed"]
            and not any(s["diagnostics"] for s in d["held_out_screens"].values())
            for d in report["directions"].values()
        )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    settings = (
        PilotSpec.model_validate_json(args.config.read_bytes()) if args.config else PilotSpec()
    )
    torch.set_num_threads(1)
    result = run_pilot(args.output, settings, screen_only=args.screen_only)
    print("Eligible", result["eligible"], "Expansion target met", result["passed"])
