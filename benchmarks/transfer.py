"""Run the optional field and feedback checks from JSON or individual switches."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pybamm
import torch

from battery.ml.field_constraints import FieldOptions
from battery.ml.joint_design import SPATIAL
from battery.ml.transfer import Condition, TransferRow, TransferStudy, evaluate, summarize
from battery.tools.citations import citation_records
from benchmarks.hybrid_weights import load_ensemble
from benchmarks.recovery_reference import source_digest
from benchmarks.state_fit import digest


def settings(args: argparse.Namespace) -> TransferStudy:
    config = json.loads(args.config.read_text()) if args.config else {}
    options = config.setdefault("options", {})
    for key in FieldOptions.model_fields:
        if getattr(args, key, None) is not None:
            options[key] = getattr(args, key)
    if args.no_feedback:
        options["feedback_tau_s"] = None
    for key in ("draws", "amplitude", "improvement"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    return TransferStudy.model_validate(config)


def worker(
    study: TransferStudy, c: Condition, profile: str, path: Path, expected: str
) -> list[dict]:
    torch.set_num_threads(1)
    group = load_ensemble(path, study.options.arm, expected)
    rows = []
    for i in range(study.draws):
        try:
            rows.append(evaluate(study, c, profile, i, group).model_dump(mode="json"))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            rows.append(dict(condition=c.model_dump(), profile=profile, draw=i, failure=str(exc)))
    return rows


def report(study: TransferStudy, records: list[dict]) -> dict:
    failures = [r for r in records if "failure" in r]
    rows = [TransferRow.model_validate(r) for r in records if "failure" not in r]
    expected = list(product(study.conditions(), study.profiles, range(study.draws)))
    if [
        (Condition.model_validate(r["condition"]), r["profile"], r["draw"]) for r in records
    ] != expected:
        raise ValueError("unexpected transfer cases")
    if any(not np.array_equal(r.q, study.parameters()[r.draw]) for r in rows):
        raise ValueError("wrong parameter draws")
    scores = [] if failures else summarize(study, rows)
    stats = {}
    if rows:
        stats["limited_positions"] = sum(r.limited_positions for r in rows)
        for label in ("before", "after"):
            stats[label] = {
                k: max(getattr(r, label).model_dump()[k] for r in rows)
                for k, v in getattr(rows[0], label).model_dump().items()
                if v is not None and k != "in_bounds"
            }
            stats[label]["in_bounds"] = all(getattr(r, label).in_bounds for r in rows)
        stats["solver_maxima"] = {
            k: max(a.model_dump()[k] for r in rows for a in r.checks.values())
            for k in rows[0].checks["SPMe"].model_dump()
        }
        stats["median_elapsed_s"] = {
            k: float(np.median([r.elapsed_s[k] for r in rows])) for k in rows[0].elapsed_s
        }
    return dict(
        citations=citation_records("chen2020"),
        completed=len(rows),
        failures=failures,
        checks=stats,
        scores=[s.model_dump(mode="json") for s in scores],
    )


def run(args: argparse.Namespace) -> None:
    study = settings(args)
    load_ensemble(args.weights, study.options.arm, args.sha256)
    expected = digest(args.weights)
    args.directory.mkdir(parents=True)
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(worker, study, c, p, args.weights, expected)
            for c, p in product(study.conditions(), study.profiles)
        ]
        for job in jobs:
            records.extend(job.result())
            print(len(records), "cases processed", flush=True)
    path = args.directory / "records.json"
    path.write_text(json.dumps(records, allow_nan=False) + "\n")
    root = Path(__file__).resolve().parents[1]
    sources = (
        *root.joinpath("battery/simulation").glob("*.py"),
        *root.joinpath("battery/ml").glob("*.py"),
        Path(__file__).resolve(),
        root / "benchmarks/hybrid_weights.py",
    )
    result = report(study, records)
    result.update(
        settings=study.model_dump(mode="json"),
        fields=SPATIAL,
        checkpoint=expected,
        source_sha256=source_digest(sources),
        records_sha256=digest(path),
        versions=dict(
            pybamm=pybamm.__version__, torch=str(torch.__version__), numpy=np.__version__
        ),
    )
    (args.directory / "report.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    if result["failures"]:
        raise SystemExit(
            f"{len(result['failures'])} failed cases. See report.json. Comparison withheld."
        )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Fresh output directory")
    p.add_argument("--config", type=Path, help="TransferStudy JSON, CLI overrides individual keys")
    p.add_argument("--weights", type=Path, default=Path("examples/generated/joint-001/weights.npz"))
    p.add_argument("--sha256", help="Expected digest for a trusted replacement checkpoint")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--arm", choices=("joint", "spatial"))
    for name in (
        "restore-initial",
        "conserve-lithium",
        "enforce-boundaries",
        "allow-transfer",
        "limit-solid",
    ):
        p.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--feedback-tau-s", type=float, help="Opt into conservative PyBaMM feedback")
    group.add_argument("--no-feedback", action="store_true")
    p.add_argument("--draws", type=int)
    p.add_argument("--amplitude", type=float)
    p.add_argument("--improvement", type=float)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
