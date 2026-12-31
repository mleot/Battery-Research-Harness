"""Prepare fresh matched particle archives or fit paired CPU models."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pybamm

from battery.ml import application_mixtures as study
from battery.ml.particle import SCALE, diffusion_constants, reference_field
from battery.tools.citations import balance_sources, citation_records

if TYPE_CHECKING:
    from battery.ml.particle_adaptive import Trial


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(out: Path, labels: int, virtual: int, workers: int) -> None:
    training, evaluation = study.design(labels, virtual)
    out.mkdir(parents=True)
    manifest = dict(
        version=1, labels=labels, virtual=virtual, pybamm=pybamm.__version__, archives={}
    )
    with ProcessPoolExecutor(workers) as pool:
        for name, currents in training.items():
            x = currents[:labels]
            y = np.empty((labels, 21, 601), dtype=np.float32)
            for i, field in enumerate(pool.map(reference_field, x)):
                if i == 0:
                    initial = float(field[0, 0])
                if not np.allclose(field[:, 0], initial, rtol=0, atol=1e-6):
                    raise ValueError("unequal initial concentrations")
                y[i] = (field - initial) / SCALE
            path = out / f"{name}.npz"
            np.savez_compressed(
                path,
                x=x,
                y=y,
                virtual=currents[labels:],
                initial=initial,
                constants=diffusion_constants(),
            )
            manifest["archives"][path.name] = digest(path)
            print("Labeled", name, flush=True)
        test = {}
        for name, currents in evaluation.items():
            test[name] = currents
            test[name + "_surface"] = np.stack([f[-1] for f in pool.map(reference_field, currents)])
        np.savez_compressed(out / "test.npz", **test)
        manifest["archives"]["test.npz"] = digest(out / "test.npz")
    (out / "design.json").write_text(json.dumps(manifest, indent=2) + "\n")


def settings(
    labels: int,
    virtual: int,
    high_capacity: bool,
    method: str,
    steps: int | None,
    data_weight: float | None,
) -> "Trial":
    """Choose the common training budget before observing any held-out scores."""
    from battery.ml.particle_adaptive import Trial

    if high_capacity and (labels != 1000 or virtual != 10000):
        raise ValueError("high capacity needs 1,000 labels and 10,000 virtual drives")
    base = Trial(
        labels=labels,
        steps=(500_000 if high_capacity else 1200) if steps is None else steps,
        points=5000 if high_capacity else 512,
        width=200 if high_capacity else 48,
        time_std=100.0 if high_capacity else 10.0,
        method=method,
        data_weight=(1000.0 if high_capacity else 1.0) if data_weight is None else data_weight,
    )
    base = replace(base, record_every=max(1, base.steps // 20))
    if base.data_weight <= 0:
        raise ValueError("hybrid comparison requires labeled profiles")
    return base


@dataclass(frozen=True)
class FitPlan:
    steps_per_fit: int
    fits: int
    total_updates: int
    collocation_points_per_profile: int
    width: int
    method: str
    data_weight: float
    device: str


def plan(
    *,
    high_capacity: bool = False,
    method: str = "fixed",
    steps: int | None = None,
    data_weight: float | None = None,
    device: str = "cpu",
) -> FitPlan:
    """Resolve the preset without reading archives, building tensors or fitting."""
    if device not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda")
    labels, virtual = (1000, 10000) if high_capacity else (120, 1200)
    spec = settings(labels, virtual, high_capacity, method, steps, data_weight)
    count = len(study.REGIMES) * len(study.SEEDS)
    return FitPlan(
        spec.steps,
        count,
        spec.steps * count,
        spec.points,
        spec.width,
        spec.method,
        spec.data_weight,
        device,
    )


def require_budget(high_capacity: bool, steps: int | None) -> None:
    if high_capacity and steps is None:
        raise ValueError(
            "high capacity requires explicit steps per fit (--steps-per-fit N). Use --dry-run to preview."
        )


def run(
    data: Path,
    out: Path,
    *,
    high_capacity: bool = False,
    method: str = "fixed",
    steps: int | None = None,
    data_weight: float | None = None,
    device: str = "cpu",
) -> dict:
    """Freeze all nine networks before loading the holdout tensors."""
    require_budget(high_capacity, steps)
    import torch

    from battery.ml.particle import operator_field
    from battery.ml.particle_adaptive import fit

    manifest = json.loads((data / "design.json").read_text())
    expected = {f"{k}.npz" for k in (*study.REGIMES, "test")}
    if (
        manifest["version"] != 1
        or manifest["pybamm"] != pybamm.__version__
        or set(manifest["archives"]) != expected
        or any(digest(data / k) != manifest["archives"][k] for k in expected)
    ):
        raise ValueError("unexpected or changed particle archive")
    base = settings(
        manifest["labels"], manifest["virtual"], high_capacity, method, steps, data_weight
    )
    training, evaluation = study.design(manifest["labels"], manifest["virtual"])
    out.mkdir(parents=True)
    records = []
    initial = None
    for name in study.REGIMES:
        with np.load(data / f"{name}.npz", allow_pickle=False) as archive:
            batch = dict(archive)
        if initial is None:
            initial = float(batch["initial"])
        if (
            not np.array_equal(np.vstack((batch["x"], batch["virtual"])), training[name])
            or len(batch["x"]) != base.labels
            or not np.allclose(batch["constants"], diffusion_constants())
            or abs(initial - float(batch["initial"])) > 1e-6
        ):
            raise ValueError("unmatched training inputs")
        for seed in study.SEEDS:
            spec = replace(base, seed=seed)
            model, info = fit(
                spec, batch["virtual"], batch["x"], batch["y"], tuple(batch["constants"]), device
            )
            path = out / f"{name}-{seed}.npz"
            np.savez_compressed(path, **model)
            records.append(
                dict(regime=name, spec=asdict(spec), weights=path.name, sha256=digest(path), **info)
            )
            print("Frozen", name, seed, round(info["elapsed_s"], 2), flush=True)
    with np.load(data / "test.npz", allow_pickle=False) as archive:
        test = dict(archive)
    if any(not np.array_equal(v, test[k]) for k, v in evaluation.items()):
        raise ValueError("unexpected evaluation drives")
    trace = dict(
        current_a=test["pulse"][0].tolist(),
        reference_mol_m3=test["pulse_surface"][0].tolist(),
        seed=study.SEEDS[0],
        predictions_mol_m3={},
    )
    for row in records:
        path = out / row["weights"]
        if digest(path) != row["sha256"]:
            raise ValueError("changed model")
        with np.load(path, allow_pickle=False) as archive:
            model = dict(archive)
        row.update(study.score(model, initial, test))
        if row["spec"]["seed"] == trace["seed"]:
            surface = operator_field(model, initial, test["pulse"][:1], np.array([1.0]))[0, 0, 0]
            trace["predictions_mol_m3"][row["regime"]] = surface.tolist()
    report = dict(
        citations=citation_records("mixed-current", *balance_sources(base.method, base.weights())),
        surface_metric="100 * mean(abs(prediction - reference)) / ptp(reference) per profile",
        time_s=study.SECONDS.tolist(),
        application_amplitudes_a=[-2.5, -0.5, 0.5, 2.5],
        profile_seeds=dict(
            smooth=7201,
            rough=7202,
            mixed=7203,
            mixed_smooth=7204,
            switching=7205,
            smooth_test=7206,
            rough_test=7207,
        ),
        version=1,
        manifest=manifest,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=device,
        source={
            str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p)
            for p in [
                Path(__file__).resolve(),
                Path(study.__file__).resolve(),
                *[
                    Path(study.__file__).resolve().with_name(k + ".py")
                    for k in ("particle", "particle_adaptive", "particle_training", "balancing")
                ],
            ]
        },
        initial_mol_m3=initial,
        examples={name: x[:4].tolist() for name, x in training.items()},
        trace=trace,
        summary=study.summarize(records),
        runs=records,
    )
    (out / "report.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    generate = actions.add_parser("prepare")
    generate.add_argument("data", type=Path)
    generate.add_argument("--workers", type=int, default=4)
    generate.add_argument("--high-capacity", action="store_true")
    train = actions.add_parser(
        "fit",
        allow_abbrev=False,
        description="Train 3 regimes × 3 seeds. Preview without reading data using --dry-run.",
    )
    train.add_argument("data", type=Path)
    train.add_argument("out", type=Path)
    train.add_argument(
        "--high-capacity",
        action="store_true",
        help="Width 200 and 5000 collocation points per profile. Preview defaults to 500000 updates per fit. Execution requires explicit steps.",
    )
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the JSON work plan and exit before archive access or training.",
    )
    train.add_argument(
        "--steps-per-fit",
        "--steps",
        dest="steps",
        action="append",
        type=int,
        help="Optimizer updates per model (default 1200, 10800 total).",
    )
    train.add_argument("--method", default="fixed", help="Loss balancing method (default fixed).")
    train.add_argument(
        "--data-weight",
        type=float,
        help="Positive labeled loss multiplier (default 1, high capacity 1000).",
    )
    train.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Training device (default cpu)."
    )
    args = parser.parse_args()
    if args.action == "prepare":
        labels, virtual = (1000, 10000) if args.high_capacity else (120, 1200)
        prepare(args.data, labels, virtual, args.workers)
    else:
        if args.steps is not None:
            if len(args.steps) != 1:
                train.error("specify steps only once")
            args.steps = args.steps[0]
        options = dict(
            high_capacity=args.high_capacity,
            method=args.method,
            steps=args.steps,
            data_weight=args.data_weight,
            device=args.device,
        )
        try:
            work = plan(**options)
            print(
                json.dumps(asdict(work)),
                file=sys.stdout if args.dry_run else sys.stderr,
                flush=True,
            )
            if args.dry_run:
                return
            require_budget(args.high_capacity, args.steps)
        except ValueError as exc:
            train.error(str(exc))

        import torch

        torch.set_num_threads(1)
        result = run(args.data, args.out, **options)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
