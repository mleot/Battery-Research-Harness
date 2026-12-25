"""Standalone training worker for a finite queue, with no evaluation data on the VM."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

SOURCES = ("balancing", "operator_zoo", "hybrid_study", "spme_training")


def sources(directory: Path) -> dict[str, str]:
    return {name: sha256((directory / f"{name}.py").read_bytes()).hexdigest() for name in SOURCES}


def worker(root: Path, expected: str, device: str) -> None:
    import numpy as np
    import torch

    if __package__:
        from battery.ml import hybrid_study as study
    else:
        import hybrid_study as study

    cuda = device == "cuda"
    accelerator = torch.cuda.get_device_name() if cuda else "cpu"
    if cuda and "T4" not in accelerator:
        raise RuntimeError("expected a Colab T4")
    path = root / "train.npz"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("training bundle digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    design = json.loads(str(data.pop("design")))
    if sources(Path(study.__file__).parent) != design["sources"]:
        raise ValueError("training code digest mismatch")
    results = []
    weights = {}
    for index, params in enumerate(design["trials"]):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        model, result = study.fit(data, study.Trial(**params), device)
        for key, value in model.state_dict().items():
            weights[f"{index}.{key}"] = value.detach().cpu().numpy()
        if cuda:
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        del model
        results.append(result)
        print(
            index,
            params["architecture"],
            params["method"],
            round(result["elapsed_s"], 2),
            flush=True,
        )
    metadata = dict(
        bundle=expected, device=accelerator, torch=str(torch.__version__), results=results
    )
    np.savez_compressed(
        root / "weights.npz", metadata=np.array(json.dumps(metadata, allow_nan=False)), **weights
    )


if __name__ == "__main__":
    directory = next(
        p for p in (Path.cwd(), Path("/"), Path("/content")) if (p / "train.part00000").exists()
    )
    (directory / "train.npz").write_bytes(
        b"".join(p.read_bytes() for p in sorted(directory.glob("train.part*")))
    )
    sys.path.insert(0, str(directory))
    worker(directory, os.environ["TRAIN_DIGEST"], "cuda")
