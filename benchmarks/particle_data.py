"""Build disjoint PyBaMM training and evaluation archives for the particle study."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from battery.ml.particle import (
    SCALE,
    application_currents,
    diffusion_constants,
    random_currents,
    reference_field,
)
from benchmarks.m50_data import HASHES, read_cell
from benchmarks.state_fit import digest


def prepare(root: Path, labels: int, virtual: int, measured: Path | None) -> None:
    root.mkdir(parents=True)
    train = {"constants": np.array(diffusion_constants())}
    test = application_currents()
    for index, length in enumerate((1.0, 0.1)):
        train[f"virtual{index}"] = random_currents(length, virtual, 100 + index)
        train[f"x{index}"] = random_currents(length, labels, 200 + index)
        test[f"id{index}"] = random_currents(length, 16, 300 + index)
    if measured:
        # Use only the first 600 seconds after a rested start. Never use observed voltage.
        traces = read_cell(measured, "03")
        test["cell03"] = np.stack(
            [
                np.r_[0.0, np.interp(np.arange(600), trace.time_s, trace.current_a)]
                for trace in traces.values()
                if trace.time_s[-1] >= 599
            ]
        )
    with ProcessPoolExecutor(4) as pool:
        for i in range(2):
            fields = np.stack(list(pool.map(reference_field, train[f"x{i}"])))
            train["initial"] = fields[0, 0, 0]
            train[f"y{i}"] = ((fields - train["initial"]) / SCALE).astype("float32")
            print("labelled", i, flush=True)
        for name, currents in list(test.items()):
            test[name + "_field"] = np.stack(list(pool.map(reference_field, currents)))
    manifest = {
        "version": "1.0",
        "pybamm": "26.12.1.0",
        "labels_per_scale": labels,
        "virtual_per_scale": virtual,
        "cell03": HASHES["03"] if measured else None,
    }
    for name, arrays in (("train", train), ("test", test)):
        path = root / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        manifest[name] = digest(path)
    (root / "design.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--labels", type=int, default=100)
    parser.add_argument("--virtual", type=int, default=10000)
    parser.add_argument("--measured", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.labels, args.virtual, args.measured)
