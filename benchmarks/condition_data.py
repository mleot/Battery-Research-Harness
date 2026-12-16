"""Generate matched PyBaMM trajectories before reserving the GPU."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pybamm

from battery.ml.conditions import cases, generate
from benchmarks.state_fit import digest


def run(root: Path, workers: int) -> None:
    root.mkdir(parents=True)
    meta = {"pybamm": pybamm.__version__, "numpy": np.__version__}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("train", "calibration", "test"):
            inputs = cases(split)
            batches = []
            for i, batch in enumerate(pool.map(generate, inputs)):
                batches.append(asdict(batch))
                if i % 24 == 23:
                    print(split, i + 1, flush=True)
            data = {k: np.stack([b[k] for b in batches]) for k in batches[0]}
            if split == "train":
                data = {
                    k: v.astype(np.float32)
                    for k, v in data.items()
                    if k in ("x", "live", "delta_mv", "delta_mol_m3", "reaction_a_m3")
                }
            path = root / f"{split}.npz"
            np.savez_compressed(path, **data)
            meta[split] = dict(sha256=digest(path), cases=[c.model_dump() for c in inputs])
            (root / "design.json").write_text(json.dumps(meta, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.root, args.workers)
