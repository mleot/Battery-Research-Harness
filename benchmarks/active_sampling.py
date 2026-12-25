"""Prospectively acquire PyBaMM labels and compare paired retraining against random."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from battery.ml.active_sampling import (
    Pool,
    acquire,
    compare,
    disagreement,
    evaluate,
    label,
    train_committee,
)

POOL_SEEDS = (90210, 90220, 90230)
TEST_SEED = 90240
MEMBERS = (113, 127, 139)
INITIAL = 4
CANDIDATES = 48
TEST = 36
STEPS = 300


def run(root: Path, budget: int = 4, diversity: float = 0.5) -> None:
    if not 1 <= budget <= CANDIDATES or not 0 <= diversity <= 1:
        raise ValueError("budget must be 1–48 drives and diversity weight in [0, 1]")
    root.mkdir(parents=True)
    seen = set()

    def draw(size: int, seed: int) -> tuple[Pool, str]:
        pool = Pool.draw(size, seed)
        digest = sha256()
        for drive, settings in zip(pool.current_a, pool.settings, strict=True):
            key = drive.astype("<f8").tobytes()
            if key in seen:
                raise ValueError("repeated input current")
            seen.add(key)
            digest.update(key)
            digest.update(settings.astype("<f8").tobytes())
        return pool, digest.hexdigest()

    def write(name: str, data: dict) -> None:
        (root / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    proposals = []
    draws = []
    for seed in POOL_SEEDS:
        pool, digest = draw(INITIAL + CANDIDATES, seed)
        initial = label(pool, list(range(INITIAL)))
        committee = train_committee(pool, initial, MEMBERS, STEPS)
        scores = disagreement(pool, INITIAL, committee)
        chosen = acquire(pool, scores, budget, diversity)
        rng = np.random.default_rng(seed + 2)
        random = (INITIAL + rng.choice(CANDIDATES, budget, replace=False)).tolist()
        proposals.append(
            dict(
                seed=seed,
                inputs_sha256=digest,
                initial=list(initial),
                spread_mv=scores.tolist(),
                active=chosen,
                random=random,
            )
        )
        draws.append((pool, initial))
        print("proposed", seed, chosen, random, flush=True)

    # No candidate labels exist until both strategies have committed every batch.
    design = dict(
        members=MEMBERS,
        steps=STEPS,
        initial=INITIAL,
        candidates=CANDIDATES,
        budget=budget,
        diversity=diversity,
        proposals=proposals,
        test_seed=TEST_SEED,
        test_count=TEST,
    )
    write("proposals.json", design)
    trained = []
    calls = 0
    for (pool, initial), row in zip(draws, proposals, strict=True):
        additions = label(pool, sorted(set(row["active"] + row["random"])))
        calls += len(initial) + len(additions)
        arms = {}
        for arm in ("active", "random"):
            labels = initial | {i: additions[i] for i in row[arm]}
            arms[arm] = train_committee(pool, labels, MEMBERS, STEPS)
        trained.append(arms)
        print("trained", row["seed"], flush=True)

    # Generate and label the shared holdout only after all refits are frozen.
    test, digest = draw(TEST, TEST_SEED)
    truth = label(test, list(range(TEST)))
    results = [
        {arm: evaluate(test, truth, committee) for arm, committee in pair.items()}
        for pair in trained
    ]
    summary = compare(results)
    report = dict(
        design=design,
        test_sha256=digest,
        training_solves=calls,
        test_solves=len(truth),
        versions={name: version(name) for name in ("pybamm", "torch", "numpy")},
        results=results,
        summary=summary,
    )
    write("report.json", report)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--diversity", type=float, default=0.5)
    args = parser.parse_args()
    run(args.root, args.budget, args.diversity)
