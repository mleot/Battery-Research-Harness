"""Local or standalone Colab entry point for the four matched training arms."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path


def fit(directory: Path, device: str, expected: str) -> None:
    import numpy as np
    import torch

    if __package__:
        from battery.ml.joint_network import ARMS, train_joint
        from battery.ml.state_network import EPOCHS, SEEDS

        source = Path(__file__).resolve().parents[1] / "battery/ml"
    else:
        from joint_network import ARMS, train_joint
        from state_network import EPOCHS, SEEDS

        source = directory
    data = directory / "train.npz"
    if sha256(data.read_bytes()).hexdigest() != expected:
        raise ValueError("training split mismatch")
    gpu = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    if device == "cuda" and "T4" not in gpu:
        raise RuntimeError("expected a T4")
    weights = {}
    with np.load(data, allow_pickle=False) as archive:
        arrays = [archive[key] for key in ("x", "target_v", "high_j", "delta_mol_m3")]
    for seed in SEEDS:
        for arm in ARMS:
            model = train_joint(*arrays, arm=arm, seed=seed, device=device)
            weights.update({f"{arm}.{seed}.{k}": v.numpy() for k, v in model.state_dict().items()})
            print("trained", arm, seed, flush=True)
    sources = {
        name: sha256((source / name).read_bytes()).hexdigest()
        for name in ("state_network.py", "joint_network.py")
    }
    weights["metadata"] = np.array(
        json.dumps(
            dict(
                train=expected,
                torch=str(torch.__version__),
                accelerator=gpu,
                seeds=SEEDS,
                epochs=EPOCHS,
                sources=sources,
            )
        )
    )
    np.savez_compressed(directory / "weights.npz", **weights)


if __name__ == "__main__":
    root = next(p for p in (Path.cwd(), Path("/"), Path("/content")) if (p / "train.npz").exists())
    sys.path.insert(0, str(root))
    fit(root, "cuda", os.environ["JOINT_TRAIN_DIGEST"])
