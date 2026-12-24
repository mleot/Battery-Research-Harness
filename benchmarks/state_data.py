"""Generate split synthetic data. Only train.npz goes to the training device."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pybamm

from battery.ml.state_design import FIELDS, TEST, TRAIN, StateStudy, generate, recipe
from benchmarks.state_fit import digest

STUDY = StateStudy()
TRAIN_IDS = [(f, i) for f in TRAIN for i in range(8)]
TEST_IDS = [(f, i) for f in TEST for i in range(2)]


def run(directory: Path, workers: int) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    meta = dict(
        settings=STUDY.model_dump(),
        fields=FIELDS,
        pybamm=pybamm.__version__,
        numpy=np.__version__,
        recipes=[recipe(*pair).model_dump() for pair in TRAIN_IDS + TEST_IDS],
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, ids in (("train", TRAIN_IDS), ("test", TEST_IDS)):
            jobs = [pool.submit(generate, STUDY, *pair) for pair in ids]
            batches = []
            for pair, job in zip(ids, jobs, strict=True):
                batches.append(asdict(job.result()))
                print(pair, flush=True)
            path = directory / f"{split}.npz"
            np.savez_compressed(
                path, **{key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
            )
            meta[split] = digest(path)
    (directory / "design.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.directory, args.workers)
