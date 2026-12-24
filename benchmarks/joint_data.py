"""Prepare separate training and held-out packages for joint DFN supervision."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pybamm

from battery.ml.joint_design import SPATIAL, TEST_IDS, TRAIN_IDS, JointStudy, generate, joint_recipe
from benchmarks.state_fit import digest

SPEC = JointStudy()


def design() -> dict:
    return dict(
        settings=SPEC.model_dump(mode="json"),
        fields=list(SPATIAL),
        recipes=[joint_recipe(p).model_dump(mode="json") for p in TRAIN_IDS + TEST_IDS],
    )


def run(directory: Path, workers: int) -> None:
    directory.mkdir(parents=True)
    meta = dict(design=design(), numpy=np.__version__, pybamm=pybamm.__version__)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, ids in (("train", TRAIN_IDS), ("test", TEST_IDS)):
            jobs = [pool.submit(generate, SPEC, pair) for pair in ids]
            arrays = []
            for pair, job in zip(ids, jobs, strict=True):
                arrays.append(asdict(job.result()))
                print(pair, flush=True)
            data = {k: np.concatenate([row[k] for row in arrays]) for k in arrays[0]}
            if name == "train":
                # No need to transmit the raw spatial profiles or the SPMe Jacobian.
                data["delta_mol_m3"] = (data.pop("high_mol_m3") - data.pop("low_mol_m3")).astype(
                    np.float32
                )
                del data["low_j"]
            path = directory / f"{name}.npz"
            np.savez_compressed(path, **data)
            meta[name] = digest(path)
    (directory / "design.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.directory, args.workers)
