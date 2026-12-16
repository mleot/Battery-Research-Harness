"""Fit and export two numerical ensembles without serializing executable objects."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path


def fit(root: Path, expected: str, device: str) -> None:
    import numpy as np
    import torch

    if __package__:
        from battery.ml.condition_training import EPOCHS, SEEDS, coefficients, train_member

        source = Path(__file__).resolve().parents[1] / "battery/ml/condition_training.py"
    else:
        from condition_training import EPOCHS, SEEDS, coefficients, train_member

        source = root / "condition_training.py"
    data = root / "train.npz"
    if sha256(data.read_bytes()).hexdigest() != expected:
        raise ValueError("unexpected training archive")
    accelerator = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    if device == "cuda" and "T4" not in accelerator:
        raise RuntimeError("expected T4")
    with np.load(data, allow_pickle=False) as archive:
        x = archive["x"]
        y = np.concatenate(
            [archive["delta_mv"][..., None], archive["delta_mol_m3"].reshape(*x.shape[:2], 100)],
            axis=-1,
        )
        z = archive["live"]
        modes = coefficients(archive["reaction_a_m3"])
    weights = {}
    for name, inputs, labels in (("corrected", x, y), ("coupled", z, modes)):
        for seed in SEEDS:
            member = train_member(inputs, labels, seed, device)
            weights.update({f"{name}.{seed}.{k}": a for k, a in member.items()})
            print("trained", name, seed, flush=True)
    weights["metadata"] = np.array(
        json.dumps(
            dict(
                version="1.0",
                train=expected,
                seeds=SEEDS,
                epochs=EPOCHS,
                torch=str(torch.__version__),
                accelerator=accelerator,
                source=sha256(source.read_bytes()).hexdigest(),
            )
        )
    )
    np.savez_compressed(root / "conditions.npz", **weights)


if __name__ == "__main__":
    directory = next(
        p for p in (Path.cwd(), Path("/"), Path("/content")) if (p / "train.npz").exists()
    )
    sys.path.insert(0, str(directory))
    fit(directory, os.environ["TRAIN_DIGEST"], "cuda")
