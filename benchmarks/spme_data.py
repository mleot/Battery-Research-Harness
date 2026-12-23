"""Produce verified synthetic train/validation/test splits. Keep evaluation local."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from battery.ml.spme_design import challenge, conditions, forcing, inputs, operators, reference
from benchmarks.state_fit import digest


def prepare(root: Path) -> None:
    root.mkdir(parents=True)
    design = {}
    with ProcessPoolExecutor(4) as pool:
        for name, current, seed in (
            ("train", forcing(64, 1101), 1102),
            ("validation", forcing(24, 2101), 2102),
            ("test", challenge(), 3102),
        ):
            settings = conditions(len(current), seed)
            rows = pool.map(reference, [(x, *s) for x, s in zip(current, settings, strict=True)])
            salt, voltage, gradient, base = map(np.stack, zip(*rows, strict=True))
            arrays = dict(current=current, settings=settings, salt=salt, voltage=voltage)
            if name == "train":
                virtual = inputs(forcing(512, 1103))
                arrays.update(
                    **inputs(current),
                    gradient=gradient,
                    base=base,
                    **operators(),
                    virtual_x=virtual["x"],
                    virtual_z=virtual["z"],
                )
                arrays = {k: v.astype("float32") for k, v in arrays.items()}
            path = root / f"{name}.npz"
            np.savez_compressed(path, **arrays)
            design[name] = digest(path)
            print(name, len(current), flush=True)
    (root / "design.json").write_text(json.dumps(design, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
