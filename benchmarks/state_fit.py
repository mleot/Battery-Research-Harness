"""Standalone training entry point for a temporary Colab runtime or local Python."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def fit_archive(directory: Path, device: str, expected: str) -> None:
    import numpy as np
    import torch

    if __package__:
        from battery.ml.state_network import EPOCHS, SEEDS, train
    else:
        from state_network import EPOCHS, SEEDS, train

    data = directory / "train.npz"
    if digest(data) != expected:
        raise ValueError("training digest mismatch")
    if device == "cuda" and "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("expected a Colab T4")
    weights = {}
    with np.load(data, allow_pickle=False) as batch:
        for seed in SEEDS:
            for name in ("masked", "state"):
                model = train(
                    batch["features"],
                    batch["spme_v"],
                    batch["dfn_v"],
                    states=name == "state",
                    seed=seed,
                    device=device,
                )
                weights.update(
                    {f"{name}.{seed}.{k}": v.numpy() for k, v in model.state_dict().items()}
                )
                print("trained", name, seed, flush=True)
    weights["metadata"] = np.array(
        json.dumps(
            dict(
                train=digest(data),
                torch=str(torch.__version__),
                accelerator=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                seeds=SEEDS,
                epochs=EPOCHS,
                network=digest(
                    Path(__file__).resolve().parents[1] / "battery/ml/state_network.py"
                    if __package__
                    else directory / "state_network.py"
                ),
            )
        )
    )
    np.savez_compressed(directory / "weights.npz", **weights)


if __name__ == "__main__":
    root = next(p for p in (Path.cwd(), Path("/"), Path("/content")) if (p / "train.npz").exists())
    sys.path.insert(0, str(root))
    fit_archive(root, "cuda", os.environ["STATE_TRAIN_DIGEST"])
