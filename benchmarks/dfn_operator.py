"""Fit three compact DFN potential operators and test frozen corrections on CPU."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pybamm
import torch

from battery.ml import dfn_operator as dfn
from battery.simulation import solver
from battery.tools.citations import citation_records
from benchmarks.state_fit import digest


def _solve(current_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low = np.stack([dfn.solve_mv(x, dfn=False) for x in current_a])
    high = np.stack([dfn.solve_mv(x, dfn=True) for x in current_a])
    return low, high


def run(out: Path) -> dict:
    design = dfn.Design()
    out.mkdir(parents=True)
    train = dfn.profiles("train")
    test = dfn.profiles("test")
    x = np.stack(list(train.values()))
    u = np.stack(list(test.values()))
    if len(np.unique(np.concatenate((x, u)), axis=0)) != len(x) + len(u):
        raise ValueError("profiles overlap")
    start = perf_counter()
    spme, reference = _solve(x)
    train_path = out / "train.npz"
    np.savez_compressed(train_path, current_a=x, spme_mv=spme, dfn_mv=reference)
    training_start = perf_counter()
    model = dfn.fit(design, x, reference - spme)
    training_s = perf_counter() - training_start
    weights = out / "weights.npz"
    np.savez_compressed(weights, **model.arrays())
    with np.load(weights, allow_pickle=False) as handle:
        frozen = dfn.restore(design, dict(handle))
    # Evaluate only after fitting and round-tripping all weights.
    base, target = _solve(u)
    predictions = {"spme": base, **{k: base + v for k, v in frozen.corrections_mv(u).items()}}
    holdout = out / "test.npz"
    np.savez_compressed(
        holdout, current_a=u, dfn_mv=target, **{k + "_mv": v for k, v in predictions.items()}
    )
    families = np.array([name.split("-")[0] for name in test])
    sets = {
        "pooled": np.ones(len(test), dtype=bool),
        **{k: families == k for k in sorted(set(families.tolist()))},
    }
    scores = {
        k: {
            method: dfn.errors_mv(values[idx], target[idx])
            for method, values in predictions.items()
        }
        for k, idx in sets.items()
    }
    record = dict(
        citations=citation_records("chen2020"),
        version="1.0",
        design=asdict(design),
        torch=str(torch.__version__),
        numpy=np.__version__,
        pybamm=pybamm.__version__,
        cpu_threads=torch.get_num_threads(),
        sources={m.__name__: digest(Path(m.__file__)) for m in (dfn, solver)},
        runner=digest(Path(__file__)),
        artifacts={p.name: digest(p) for p in (train_path, weights, holdout)},
        training_s=training_s,
        wall_s=perf_counter() - start,
        parameters_per_seed=sum(p.numel() for p in frozen.members[0].parameters()),
        training_profiles=list(train),
        test_profiles=list(test),
        rms_scale_mv={k: float(model.scale_mv[g.start]) for k, g in dfn.GROUPS.items()},
        rmse_mv=scores,
        paired_rmse_mv={
            name: {m: dfn.errors_mv(v[i], target[i]) for m, v in predictions.items()}
            for i, name in enumerate(test)
        },
    )
    (out / "report.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.out)
    print(json.dumps(report["rmse_mv"], indent=2))
