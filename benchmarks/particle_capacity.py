"""Run a paired capacity and label sweep at a single fixed current smoothness."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from battery.ml.particle_adaptive import Trial
from benchmarks.particle_adaptive import run


def schedule(
    steps: int, seed: int, widths: tuple[int, ...], budgets: tuple[int, ...]
) -> list[Trial]:
    """Share the physics control across label budgets. Keep sample and initialization seeds paired."""
    if (
        not widths
        or not budgets
        or len(set(widths)) != len(widths)
        or len(set(budgets)) != len(budgets)
    ):
        raise ValueError("supply distinct widths and label counts")
    trials = []
    for width in widths:
        base = Trial(
            width=width,
            steps=steps,
            seed=seed,
            points=512,
            time_std=10.0,
            record_every=max(1, steps // 50),
        )
        trials.append(replace(base, data_weight=0))
        for n in budgets:
            fixed = replace(base, labels=n)
            trials.extend(
                [
                    replace(fixed, pde_weight=0, boundary_weight=0),
                    fixed,
                    replace(fixed, method="annealing"),
                ]
            )
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--length", type=float, choices=(1.0, 0.1), default=0.1)
    parser.add_argument("--widths", type=int, nargs="+", default=[48, 96])
    parser.add_argument("--budgets", type=int, nargs="+", default=[100, 1000])
    args = parser.parse_args()
    torch.set_num_threads(1)
    trials = schedule(args.steps, args.seed, tuple(args.widths), tuple(args.budgets))
    report = run(args.data, args.out, args.length, trials)
    for t in report["trials"]:
        spec = t["spec"]
        print(
            spec["width"],
            spec["method"],
            spec["labels"] if spec["data_weight"] else 0,
            t["active_weights"],
            t["scores"]["application"],
        )
