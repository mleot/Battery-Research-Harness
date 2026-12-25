"""Execute one bounded particle chunk on a named Colab VM. No holdouts or solver."""

import hashlib
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def unpack(root: Path, code_sha256: str, train_sha256: str) -> Path:
    """Verify the host-selected sources before import and arrays before first use."""
    code = root / "particle-code.zip"
    if _digest(code) != code_sha256:
        raise ValueError("changed training sources")
    directory = root / "particle-lib"
    with ZipFile(code) as archive:
        archive.extractall(directory)
    target = root / "particle-train.npz"
    if not target.exists():
        with target.open("xb") as out:
            for part in sorted(root.glob("particle-train.part*")):
                out.write(part.read_bytes())
    if _digest(target) != train_sha256:
        raise ValueError("changed training arrays")
    return directory


def advance(root: Path, contract: dict, device: str, prior: str, steps: int) -> None:
    """Use an explicit prior digest so stale or missing uploads cannot restart the fit."""
    import torch

    from battery.ml.particle_adaptive import Trial, fit
    from battery.ml.particle_checkpoint import Chunk
    from benchmarks.particle_worker import _identity, _load, _save

    job = contract["job"]
    spec = Trial(**job["spec"])
    identity = _identity(job, contract["design"], device)
    if device == "cuda" and "T4" not in identity["device"]:
        raise RuntimeError("expected a Colab T4")
    identity["bundle_sha256"] = contract["bundle_sha256"]
    identity["remote_runner"] = _digest(root / "particle-lib/benchmarks/particle_colab_fit.py")
    if any(identity.get(k) != v for k, v in contract.items()):
        raise ValueError("worker code or job does not match the selected contract")
    checkpoint = root / "particle.checkpoint"
    if prior != (_digest(checkpoint) if checkpoint.exists() else "new"):
        raise ValueError("remote checkpoint does not match local progress")
    previous = _load(checkpoint, identity) if prior != "new" else None
    remaining = spec.steps - (previous.completed if previous else 0)
    if not 1 <= steps <= min(1000, remaining):
        raise ValueError("invalid remote update budget")
    chunk = Chunk(steps, lambda state: _save(checkpoint, identity, state), previous, steps)
    with np.load(root / "particle-train.npz", allow_pickle=False) as train:
        fit(
            spec,
            train["virtual"],
            train["x"],
            train["y"],
            tuple(map(float, train["constants"])),
            device,
            chunk=chunk,
        )
    print(
        f"Saved {steps} updates on {torch.cuda.get_device_name() if device == 'cuda' else device}",
        flush=True,
    )


def main() -> None:
    root = next(
        p for p in (Path.cwd(), Path("/"), Path("/content")) if (p / "particle-code.zip").is_file()
    )
    directory = unpack(root, os.environ["PARTICLE_CODE"], os.environ["PARTICLE_TRAIN"])
    sys.path.insert(0, str(directory))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    contract = json.loads((directory / "contract.json").read_text())
    if contract["bundle_sha256"] != os.environ["PARTICLE_TRAIN"]:
        raise ValueError("training bundle does not match the selected job")
    advance(root, contract, "cuda", os.environ["PARTICLE_PRIOR"], int(os.environ["PARTICLE_STEPS"]))


if __name__ == "__main__":
    main()
