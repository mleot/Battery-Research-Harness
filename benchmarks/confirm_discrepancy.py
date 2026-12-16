"""Re-evaluate frozen Colab networks with DFN anchors and fresh parameter draws."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from battery.ml.anchored import OperatorStudy, ResidualOperator
from battery.ml.corrected_operator import bind_methods, confirmed
from battery.ml.datasets import Family
from battery.ml.discrepancy import calibrate, fit_correction
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.ml.pilot import Recovery
from battery.ml.recovery_metrics import score
from battery.simulation.inference import fit_parameters
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import screen
from battery.simulation.solver import Simulator
from benchmarks.discrepancy import FAMILIES, digest
from benchmarks.discrepancy_reference import provenance
from benchmarks.recovery_reference import source_digest
from benchmarks.verify_physics_learning import verify

SPEC = DiscrepancySpec(amplitude=0.9, draws=12, evaluation_seed=271830, minimum_pairs=8)
ROOT = Path(__file__).resolve().parents[1]


def _weights(path: Path, expected: str) -> dict[str, bytes]:
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("expected the trusted archive digest before loading checkpoints")
    report = verify(path)
    if (
        report["runtime"]["revision"] != "48d2ec8d846674e1b82602b6672683035d0086b5"
        or OperatorStudy.model_validate(report["operator"]) != OperatorStudy()
    ):
        raise ValueError("unexpected science revision or training design")
    with ZipFile(path) as z:
        inv = json.loads(z.read("inversion.json"))
        if tuple(inv["coordinates"]) != COORDINATES:
            raise ValueError("checkpoint coordinates differ")
        with np.load(BytesIO(z.read("training.npz")), allow_pickle=False) as data:
            seen = set(map(tuple, data["q"]))
            for f in FAMILIES:
                profile = inv["profiles"][f]
                recipe = SPEC.recipe(f, "SPMe")
                if profile["recipe"] != recipe.model_dump(mode="json") or np.any(
                    np.all(data["currents_a"] == recipe.experiment.current_a, axis=1)
                ):
                    raise ValueError("unexpected or leaked current profile")
                seen.update(tuple(r["truth"]) for r in profile["observations"]["DFN"])
        if seen.intersection(map(tuple, SPEC.parameters(calibration=False))):
            raise ValueError("reused parameter draw")
        return {name: z.read(name + ".pt") for name in ("Voltage", "Jacobian")}


def _fit(job: tuple[Family, tuple[int, ...], dict[str, bytes]]) -> list[dict]:
    family, indices, weights = job
    torch.set_num_threads(1)
    spme = Simulator(SPEC.recipe(family, "SPMe"), COORDINATES)
    dfn = Simulator(SPEC.recipe(family, "DFN"), COORDINATES)
    calibration = calibrate(spme, dfn, SPEC)
    correction = fit_correction(calibration, SPEC, "tangent")
    models = {}
    for name, raw in weights.items():
        model = ResidualOperator(len(spme.time_s))
        model.load_state_dict(torch.load(BytesIO(raw), map_location="cpu", weights_only=True))
        models[name] = model
    methods = bind_methods(spme, correction, models)
    q = SPEC.parameters(calibration=False)
    output = []
    for i in indices:
        clean, j = dfn.response(q[i])
        minima = [
            screen(m, SPEC.fit.sensitivity).singular_values[-1] for m in (j, spme.response(q[i])[1])
        ]
        obs = SPEC.observations(family, i, clean)[1]
        fits = {
            name: fit_parameters(fn, obs, spme.reference, SPEC.fit) for name, fn in methods.items()
        }
        row = Recovery(row=i, truth=q[i], noise_sd_v=SPEC.fit.sensitivity.noise_sd_v, fits=fits)
        output.append(
            {"fit": row.model_dump(), "observation_v": obs.tolist(), "min_singular": minima}
        )
        print(family, i + 1, "of", SPEC.draws, flush=True)
    return output


def summarize(records: dict[str, list[dict]]) -> dict:
    scores = {}
    profiles = {}
    for family in FAMILIES:
        rows = [Recovery.model_validate(item["fit"]) for item in records[family]]
        if [r.row for r in rows] != list(range(SPEC.draws)) or not np.array_equal(
            [r.truth for r in rows], SPEC.parameters(calibration=False)
        ):
            raise ValueError("unexpected confirmation split")
        excluded = [
            i
            for i, item in enumerate(records[family])
            if min(item["min_singular"]) < 1 / SPEC.fit.sensitivity.max_log_sd
        ]
        scores[family] = score([r for r in rows if r.row not in excluded])
        profiles[family] = {
            "excluded_rows": excluded,
            "supported": scores[family].model_dump(),
            "all": score(rows).model_dump(),
        }
    return {"profiles": profiles, "passes": confirmed(scores, SPEC)}


def run(archive: Path, directory: Path, expected: str, workers: int) -> None:
    start = perf_counter()
    weights = _weights(archive, expected)
    directory.mkdir(parents=True)
    groups = max(1, workers // 2)
    jobs = [
        (f, tuple(range(k, SPEC.draws, groups)), weights) for f in FAMILIES for k in range(groups)
    ]
    records = {f: [] for f in FAMILIES}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (family, _, _), chunk in zip(jobs, pool.map(_fit, jobs), strict=True):
            records[family].extend(chunk)
    for rows in records.values():
        rows.sort(key=lambda item: item["fit"]["row"])
    path = directory / "attempts.json"
    path.write_text(json.dumps(records, allow_nan=False) + "\n")
    summary = summarize(json.loads(path.read_text()))
    controls, versions = provenance()
    summary.update(
        settings=SPEC.model_dump(),
        archive_sha256=expected,
        versions={**versions, "torch": str(torch.__version__)},
        elapsed_s=perf_counter() - start,
        attempts_sha256=sha256(path.read_bytes()).hexdigest(),
        controls_source_sha256=controls,
        comparison_source_sha256=digest(),
        source_sha256=source_digest(
            (
                Path(__file__).resolve(),
                ROOT / "battery/ml/corrected_operator.py",
                ROOT / "battery/ml/anchored.py",
            )
        ),
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Confirmation", summary["passes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--sha256", help="Expected SHA-256 of a trusted re-run. Defaults to the recorded CLI study."
    )
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    expected = (
        args.sha256
        or json.loads((ROOT / "docs/evidence/physics-learning-cli.json").read_text())[
            "archive_sha256"
        ]
    )
    run(args.archive, args.directory, expected, args.workers)
