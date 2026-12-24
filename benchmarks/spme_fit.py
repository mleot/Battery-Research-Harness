"""Export the paired nonlinear SPMe models as numerical arrays."""

import json
import os
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter


def fit(root: Path, expected: str, device: str) -> None:
    import numpy as np
    import torch

    if __package__:
        from battery.ml import spme_training as training
    else:
        import spme_training as training

    accelerator = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    if device == "cuda" and "T4" not in accelerator:
        raise RuntimeError("expected a Colab T4")
    path = root / "train.npz"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("training digest mismatch")
    spec = training.Training()
    start = perf_counter()
    with np.load(path, allow_pickle=False) as archive:
        weights = training.train(dict(archive), spec, device)
    if not all(np.isfinite(a).all() for a in weights.values()):
        raise FloatingPointError("invalid coefficient export")
    info = dict(
        version="1.0",
        train=expected,
        source=sha256(Path(training.__file__).read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        accelerator=accelerator,
        elapsed_s=perf_counter() - start,
        spec=asdict(spec),
        arms=spec.arms(),
    )
    print(info, flush=True)
    np.savez_compressed(root / "spme.npz", metadata=np.array(json.dumps(info)), **weights)


if __name__ == "__main__":
    directory = next(
        p for p in (Path.cwd(), Path("/"), Path("/content")) if (p / "train.part00000").exists()
    )
    (directory / "train.npz").write_bytes(
        b"".join(p.read_bytes() for p in sorted(directory.glob("train.part*")))
    )
    sys.path.insert(0, str(directory))
    fit(directory, os.environ["TRAIN_DIGEST"], "cuda")
