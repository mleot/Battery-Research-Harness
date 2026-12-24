"""Post-pilot diagnostic on fresh draws at one familiar amplitude, without retraining."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np

from battery.domain.provenance import AnalysisProvenance, ArtifactRef
from battery.ml.pilot import PilotSpec, Recovery
from battery.simulation.inference import fit_parameters
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import screen
from battery.simulation.solver import Simulator
from battery.tools.prediction import load_operator, read_verified


def diagnose(root: Path, seed: int = 20261215) -> dict:
    report = (root / "report.json").read_bytes()
    source = json.loads(report)
    provenance = AnalysisProvenance.model_validate_json(
        read_verified(root, ArtifactRef.model_validate(source["provenance"]))
    )
    spec = PilotSpec.model_validate(provenance.resolved_config)
    if source["screen_only"] or not source["eligible"]:
        raise ValueError("a completed transfer pilot is required")
    draws = np.random.default_rng(seed).uniform(
        -spec.fit.log_bound, spec.fit.log_bound, (spec.test_count, len(COORDINATES))
    )
    results = {}
    for direction, record in source["directions"].items():
        models = {
            k: load_operator(root, ArtifactRef.model_validate(v))
            for k, v in record["models"].items()
        }
        if models["A"].artifact.dataset_manifest != models["B"].artifact.dataset_manifest:
            raise ValueError("matched training data required")
        manifest = models["A"].manifest
        with np.load(BytesIO(read_verified(root, manifest.samples)), allow_pickle=False) as data:
            previous = {tuple(row) for row in data["q"]}
            if any(tuple(q) in previous for q in draws):
                raise ValueError("draw overlaps original pilot")
            # Third training profile is the 0.95 amplitude recipe in pilot v1.
            program = int(data["program"][manifest.split.train[2]])
        sim = Simulator(manifest.simulations[program], COORDINATES)
        if sim.reference != manifest.reference:
            raise ValueError("coordinate reference mismatch")
        recipe = sim.spec.experiment
        responses = {k: op.response(recipe) for k, op in models.items()}
        rows = []
        omitted = []
        for idx, q in enumerate(draws):
            v, j = sim.response(q)
            resolution = screen(j, spec.fit.sensitivity)
            if resolution.diagnostics:
                omitted.append(dict(row=idx, truth=q.tolist(), screen=resolution.model_dump()))
                continue
            fits = {
                k: fit_parameters(response, v, sim.reference, spec.fit)
                for k, response in responses.items()
            }
            rows.append(Recovery(row=idx, noise_sd_v=0, truth=q, fits=fits))
        paired = [r for r in rows if all(f.estimates for f in r.fits.values())]
        results[direction] = dict(
            protocol=recipe.protocol_id,
            omitted=omitted,
            paired_count=len(paired),
            methods={
                k: dict(
                    median_absolute_log_error=median(e for r in paired for e in r.errors(k))
                    if paired
                    else None,
                    bound_hits=sum(
                        any(w.code == "at_bound" for w in r.fits[k].diagnostics) for r in rows
                    ),
                    failures=sum(not r.fits[k].estimates for r in rows),
                )
                for k in models
            },
            fits=[r.model_dump() for r in rows],
        )
    return dict(
        report_sha256=sha256(report).hexdigest(), seed=seed, noise_sd_v=0, directions=results
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(diagnose(parser.parse_args().root), indent=2, allow_nan=False))
