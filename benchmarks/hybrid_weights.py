"""Load one verified ensemble independently from the large study input archives."""

import json
from pathlib import Path

import numpy as np
import torch

from battery.ml.joint_network import ARMS, JointResidual
from battery.ml.state_network import SEEDS
from benchmarks.state_fit import digest

ROOT = Path(__file__).resolve().parents[1]


def load_ensemble(path: Path, arm: str, expected: str | None = None) -> tuple[JointResidual, ...]:
    pinned = json.loads((ROOT / "docs/evidence/joint-dfn.json").read_text())
    if arm not in ARMS or digest(path) != (expected or pinned["sha256"]["weights.npz"]):
        raise ValueError("unexpected ensemble or checkpoint digest")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if tuple(meta["seeds"]) != SEEDS or meta["sources"] != {
            k: digest(ROOT / "battery/ml" / k) for k in ("state_network.py", "joint_network.py")
        }:
            raise ValueError("training sources or seeds differ")
        group = []
        for seed in SEEDS:
            model = JointResidual(arm)
            model.load_state_dict(
                {k: torch.from_numpy(data[f"{arm}.{seed}.{k}"]) for k in model.state_dict()}
            )
            group.append(model.double().eval())
    return tuple(group)
