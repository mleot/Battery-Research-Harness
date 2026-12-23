"""Local and Colab numerical export for the paired particle study."""

import json
import os
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter


def fit(root: Path, expected: str, device: str, time_control: bool = False) -> None:
    import numpy as np
    import torch

    if __package__:
        from battery.ml import particle_training as training
    else:
        import particle_training as training

    path = root / "train.npz"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("unexpected training digest")
    accelerator = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    if device == "cuda" and "T4" not in accelerator:
        raise RuntimeError("expected T4")
    arrays = {}
    runs = []
    with np.load(path, allow_pickle=False) as data:
        specs = (
            {1: training.Training(5000, 512, 48, 10.0)}
            if time_control
            else {
                0: training.Training(2500, 256, 32, 10.0),
                1: training.Training(5000, 512, 48, 100.0),
            }
        )
        for i, spec in specs.items():
            start = perf_counter()
            model = training.train(
                spec,
                data[f"virtual{i}"],
                data[f"x{i}"],
                data[f"y{i}"],
                tuple(map(float, data["constants"])),
                device,
            )
            if not all(np.isfinite(a).all() for a in model.values()):
                raise FloatingPointError("invalid operator")
            arrays.update({f"{i}.{k}": v for k, v in model.items()})
            runs.append(dict(spec=asdict(spec), arms=spec.arms(), elapsed_s=perf_counter() - start))
            print("completed", i, runs[-1]["elapsed_s"], flush=True)
        arrays["initial"] = data["initial"]
    arrays["metadata"] = np.array(
        json.dumps(
            dict(
                version="1.0",
                runs=runs,
                train=expected,
                torch=str(torch.__version__),
                accelerator=accelerator,
                source=sha256(Path(training.__file__).read_bytes()).hexdigest(),
            )
        )
    )
    np.savez_compressed(root / ("control.npz" if time_control else "operators.npz"), **arrays)


if __name__ == "__main__":
    directory = next(
        p for p in (Path.cwd(), Path("/"), Path("/content")) if (p / "train.npz").exists()
    )
    sys.path.insert(0, str(directory))
    fit(directory, os.environ["TRAIN_DIGEST"], "cuda", os.environ.get("TIME_CONTROL") == "1")
