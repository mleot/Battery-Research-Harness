"""Compare particle loss policies locally on a verified benchmarks.particle_data archive."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from battery.ml import balancing, particle, particle_adaptive, particle_training
from battery.ml.balancing import METHODS
from battery.ml.particle_adaptive import Trial, fit, score
from battery.tools.citations import balance_sources, citation_records
from benchmarks.state_fit import digest


def run(root: Path, output: Path, length: float, trials: list[Trial], device: str = "cpu") -> dict:
    """Fit and score every requested configuration, keeping holdouts out of training."""
    if length not in (1.0, 0.1) or not trials or len(set(trials)) != len(trials):
        raise ValueError("require distinct trials and a supported training length scale")
    scale = (1.0, 0.1).index(length)
    design = json.loads((root / "design.json").read_text())
    for split in ("train", "test"):
        if digest(root / f"{split}.npz") != design[split]:
            raise ValueError(f"changed {split} data")
    with np.load(root / "train.npz", allow_pickle=False) as train:
        initial = float(train["initial"])
        constants = tuple(map(float, train["constants"]))
        virtual = train[f"virtual{scale}"]
        x, y = train[f"x{scale}"], train[f"y{scale}"]
    if any(spec.data_weight and spec.labels > len(x) for spec in trials):
        raise ValueError("label budget exceeds training archive")
    with np.load(root / "test.npz", allow_pickle=False) as holdout:
        test = dict(holdout)
    output.mkdir(parents=True)
    sources = (balancing, particle, particle_adaptive, particle_training)
    report = dict(
        version="1.0",
        metric="mean surface NMAPE (%) against synthetic SPM",
        length=length,
        design=design,
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        torch=str(torch.__version__),
        source={m.__name__: digest(Path(m.__file__)) for m in sources},
        runner=digest(Path(__file__)),
        trials=[],
    )
    for index, spec in enumerate(trials):
        arrays, details = fit(spec, virtual, x, y, constants, device)
        scores = score(arrays, initial, test, scale)
        path = output / f"operator-{index:03d}.npz"
        np.savez_compressed(path, initial=initial, **arrays)
        report["trials"].append(
            dict(
                spec=asdict(spec),
                citations=citation_records(
                    "particle", *balance_sources(spec.method, spec.weights())
                ),
                active_weights=spec.weights(),
                artifact=path.name,
                sha256=digest(path),
                scores=scores,
                **details,
            )
        )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=float, choices=(1.0, 0.1), default=0.1)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--data-weights", nargs="+", type=float, default=[1.0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for option in (
        "steps",
        "labels",
        "points",
        "width",
        "time_std",
        "record_every",
        "seed",
        "pde_weight",
        "boundary_weight",
        "inventory_weight",
    ):
        default = getattr(Trial, option)
        parser.add_argument("--" + option.replace("_", "-"), type=type(default), default=default)
    args = vars(parser.parse_args())
    root, output = args.pop("root"), args.pop("output")
    length, device = args.pop("length"), args.pop("device")
    methods, data_weights = args.pop("methods"), args.pop("data_weights")
    template = Trial(**args)
    trials = [replace(template, method=m, data_weight=w) for m in methods for w in data_weights]
    report = run(root, output, length, trials, device)
    for trial in report["trials"]:
        print(trial["spec"]["method"], trial["spec"]["data_weight"], trial["scores"])


if __name__ == "__main__":
    main()
