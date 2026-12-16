"""Fit and evaluate fixed-recipe SPMe corrections on saved DFN controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from battery.ml.datasets import Family
from battery.ml.discrepancy import (
    ORDERS,
    Calibration,
    calibrate,
    decide,
    fit_correction,
    prediction_error,
)
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.ml.pilot import Recovery
from battery.ml.recovery_metrics import score
from battery.simulation.inference import fit_parameters
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import check_derivatives
from battery.simulation.solver import Simulator
from benchmarks.discrepancy_reference import Control, Reference, read_reference
from benchmarks.recovery_reference import source_digest

FAMILIES: tuple[Family, ...] = ("pulse", "wave")
GROUPS = ("clean", "noisy")


def _prepare(job: tuple[Family, DiscrepancySpec, Path]) -> dict:
    family, spec, out = job
    start = perf_counter()
    spme = Simulator(spec.recipe(family, "SPMe"), COORDINATES)
    dfn = Simulator(spec.recipe(family, "DFN"), COORDINATES)
    errors = {
        s.spec.model.family: check_derivatives(s, np.zeros(4), spec.fit.sensitivity)
        for s in (spme, dfn)
    }
    if any(max(v) > spec.fit.sensitivity.max_relative_error for v in errors.values()):
        raise ValueError("solver Jacobian failed central differences")
    checked = perf_counter()
    data = calibrate(spme, dfn, spec, quadratic=True)
    model = fit_correction(data, spec, "quadratic")
    np.savez_compressed(
        out / f"{family}.npz",
        nominal_v=data.nominal_v,
        nominal_j=data.nominal_j,
        q=data.q,
        delta_v=data.delta_v,
        weights_v=model.weights_v,
    )
    print(family, "calibrated", flush=True)
    return {
        "spme": spme.spec.model_dump(),
        "dfn": dfn.spec.model_dump(),
        "nominal_derivative_errors": errors,
        "build_and_checks_s": checked - start,
        "calibration_s": perf_counter() - checked,
    }


def _load(out: Path, family: Family, spec: DiscrepancySpec) -> Calibration:
    with np.load(out / f"{family}.npz", allow_pickle=False) as z:
        data = Calibration(
            spec.recipe(family, "SPMe"), z["nominal_v"], z["nominal_j"], z["q"], z["delta_v"]
        )
        weights = fit_correction(data, spec, "quadratic").weights_v
        if not np.allclose(z["weights_v"], weights, rtol=1e-10, atol=1e-13):
            raise ValueError("coefficient mismatch")
    return data


def _fit_group(job: tuple[Family, int, DiscrepancySpec, tuple[Control, ...], Path]) -> None:
    family, group, spec, controls, out = job
    data = _load(out, family, spec)
    spme = Simulator(data.recipe, COORDINATES)
    methods = {k: fit_correction(data, spec, k).bind(spme) for k in ORDERS}
    sigma = (0.0, spec.fit.sensitivity.noise_sd_v)[group]
    rows = []
    for c in controls:
        obs = spec.observations(family, c.row, np.asarray(c.dfn_v))[group]
        fits = {"DFN": c.dfn_fits[group], "SPMe": c.spme_fits[group]}
        for name, fn in methods.items():
            fits[name] = fit_parameters(fn, obs, spme.reference, spec.fit)
        rows.append(Recovery(row=c.row, truth=c.truth, noise_sd_v=sigma, fits=fits))
        print(family, GROUPS[group], c.row + 1, "of", len(controls), flush=True)
    _write(out / f"{family}-{GROUPS[group]}.json", [r.model_dump() for r in rows])


def _write(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _forward(controls: tuple[Control, ...], data: Calibration, spec: DiscrepancySpec) -> dict:
    corrections = {k: fit_correction(data, spec, k) for k in ORDERS}
    results = {}
    for name in ("SPMe", *ORDERS):
        errors = []
        for c in controls:
            v, j = np.array(c.spme_v), np.array(c.spme_j)
            if name in corrections:
                dv, dj = corrections[name].delta(np.asarray(c.truth))
                v += dv
                j += dj
            errors.append(prediction_error(v, j, np.asarray(c.dfn_v), np.asarray(c.dfn_j)))
        results[name] = {
            key: float(np.median([getattr(e, key) for e in errors]))
            for key in errors[0].model_dump()
        }
    return results


def summarize(ref: Reference, out: Path) -> dict:
    profiles = {}
    noisy = {}
    for family in FAMILIES:
        controls = ref.profiles[family]
        data = _load(out, family, ref.spec)
        excluded = [c.row for c in controls if any(s.diagnostics for s in c.screens)]
        groups = {}
        for i, group in enumerate(GROUPS):
            rows = [
                Recovery.model_validate(r)
                for r in json.loads((out / f"{family}-{group}.json").read_text())
            ]
            sigma = (0.0, ref.spec.fit.sensitivity.noise_sd_v)[i]
            for row, c in zip(rows, controls, strict=True):
                if (
                    row.row != c.row
                    or row.truth != c.truth
                    or row.noise_sd_v != sigma
                    or set(row.fits) != {"DFN", "SPMe", *ORDERS}
                    or row.fits["DFN"] != c.dfn_fits[i]
                    or row.fits["SPMe"] != c.spme_fits[i]
                    or any(
                        tuple(a.start for a in f.attempts) != ref.spec.fit.starts
                        for f in row.fits.values()
                    )
                ):
                    raise ValueError("unmatched inverse comparison")
            scores = score([r for r in rows if r.row not in excluded])
            groups[group] = scores.model_dump()
            if excluded:
                groups[group + "_all"] = score(rows).model_dump()
            if group == "noisy":
                noisy[family] = scores
        profiles[family] = {
            "excluded_rows": excluded,
            "scores": groups,
            "forward_all_medians": _forward(controls, data, ref.spec),
            "min_singular_values": [
                min(s.singular_values[-1] for s in c.screens) for c in controls
            ],
        }
    return {
        "profiles": profiles,
        "decision": decide(noisy["pulse"], noisy["wave"], ref.spec).model_dump(),
    }


def digest() -> str:
    root = Path(__file__).resolve().parents[1]
    return source_digest(
        (
            Path(__file__).resolve(),
            root / "battery/ml/discrepancy.py",
            root / "battery/ml/recovery_metrics.py",
        )
    )


def run(directory: Path, workers: int) -> None:
    start = perf_counter()
    controls = directory / "controls.json"
    ref = read_reference(controls)
    source = digest()
    out = directory / "comparison"
    out.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        metadata = list(pool.map(_prepare, [(f, ref.spec, out) for f in FAMILIES]))
        jobs = [(f, i, ref.spec, ref.profiles[f], out) for f in FAMILIES for i in (0, 1)]
        list(pool.map(_fit_group, jobs))
    if source != digest() or ref != read_reference(controls):
        raise ValueError("study changed during fitting")
    artifacts = [controls, *sorted(out.iterdir())]
    summary = summarize(ref, out)
    summary.update(
        settings=ref.spec.model_dump(),
        versions=ref.versions,
        coordinates=COORDINATES,
        reference=[p.model_dump() for p in ref.reference],
        source_sha256=source,
        control_source_sha256=ref.source_sha256,
        control_elapsed_s=ref.elapsed_s,
        comparison_elapsed_s=perf_counter() - start,
        calibration=dict(zip(FAMILIES, metadata, strict=True)),
        artifacts={
            str(p.relative_to(directory)): sha256(p.read_bytes()).hexdigest() for p in artifacts
        },
    )
    _write(out / "summary.json", summary)
    print("Saved", out / "summary.json", summary["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    run(args.directory, args.workers)
