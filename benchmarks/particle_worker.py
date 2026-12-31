"""Local bounded particle worker. Checkpoints contain numbers and JSON only."""

import hashlib
import io
import json
import os
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

from battery.ml import (
    balancing,
    particle_adaptive,
    particle_checkpoint,
    particle_training,
)
from battery.ml.particle_adaptive import Trial, fit, score
from battery.ml.particle_checkpoint import Chunk, Snapshot
from benchmarks.state_fit import digest

# The largest queue job stores about 4 MB of float32 weights and Adam moments.
LIMIT = 16 * 1024 * 1024


def _save(path: Path, identity: dict, snapshot: Snapshot) -> None:
    manifest = json.dumps(
        dict(
            identity=identity,
            completed=snapshot.completed,
            elapsed_s=snapshot.elapsed_s,
            history=snapshot.history,
        ),
        allow_nan=False,
    ).encode()
    buffer = io.BytesIO()
    np.savez(buffer, manifest=np.frombuffer(manifest, dtype=np.uint8), **snapshot.tensors)
    payload = buffer.getbuffer()
    if len(payload) > LIMIT:
        raise ValueError("oversized particle checkpoint")
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(hashlib.sha256(payload).digest())
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_checkpoint(path: Path) -> tuple[dict, Snapshot]:
    with path.open("rb") as handle:
        expected = handle.read(32)
        payload = handle.read(LIMIT + 1)
    if len(payload) > LIMIT or hashlib.sha256(payload).digest() != expected:
        raise ValueError("invalid checkpoint digest or size")
    with ZipFile(io.BytesIO(payload)) as archive:
        items = archive.infolist()
        if (
            len(items) > 64
            or len(set(archive.namelist())) != len(items)
            or any(i.compress_type != ZIP_STORED for i in items)
            or sum(i.file_size for i in items) > LIMIT
        ):
            raise ValueError("invalid checkpoint archive")
    with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
        metadata = json.loads(saved["manifest"].tobytes())
        identity = metadata["identity"]
        arrays = {k: saved[k] for k in saved.files if k != "manifest"}
    steps, elapsed, history = metadata["completed"], metadata["elapsed_s"], metadata["history"]
    if type(steps) is not int or steps < 1 or not (0 <= elapsed < float("inf")):
        raise ValueError("invalid checkpoint progress")
    return identity, Snapshot(steps, elapsed, history, arrays)


def validate_progress(snapshot: Snapshot, spec: dict) -> None:
    steps = snapshot.completed
    if steps > spec["steps"]:
        raise ValueError("invalid checkpoint progress")
    recorded = list(range(0, steps, spec["record_every"]))
    if steps == spec["steps"] and recorded[-1] != steps - 1:
        recorded.append(steps - 1)
    if [row["step"] for row in snapshot.history] != recorded:
        raise ValueError("invalid checkpoint history")


def _load(path: Path, identity: dict) -> Snapshot:
    actual, snapshot = read_checkpoint(path)
    if actual != identity:
        raise ValueError("checkpoint belongs to different job, data, code or runtime")
    validate_progress(snapshot, identity["job"]["spec"])
    return snapshot


def _identity(job: dict, design: dict, device: str) -> dict:
    modules = (balancing, particle_adaptive, particle_checkpoint, particle_training)
    source = {m.__name__: digest(Path(m.__file__)) for m in modules}
    source["battery.ml.particle"] = digest(
        Path(particle_adaptive.__file__).with_name("particle.py")
    )
    return dict(
        version="1.0",
        metric="mean surface NMAPE (%) against synthetic SPM",
        job=job,
        design=design,
        length=job["length"],
        runner=digest(Path(__file__)),
        queue_sha256=digest(Path(__file__).with_name("particle_queue.py")),
        source=source,
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        runtime=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            machine=platform.machine(),
            threads=torch.get_num_threads(),
            precision=torch.get_float32_matmul_precision(),
            dtype=str(torch.get_default_dtype()),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            cuda=torch.version.cuda,
            cublas=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        ),
        torch=str(torch.__version__),
    )


def work(
    data: Path,
    destination: Path,
    checkpoint: Path,
    job: dict,
    design: dict,
    device: str,
    *,
    resume: bool,
    max_steps: int,
    every: int,
    units_per_hour: float | None,
) -> dict:
    """Advance one bound job. Publish the original report format only when fully scored."""
    if units_per_hour is not None and not 0 < units_per_hour < float("inf"):
        raise ValueError("supply a positive finite compute unit rate")
    if checkpoint.exists() and not resume:
        raise FileExistsError("use --resume for existing progress")
    identity = _identity(job, design, device)
    previous = _load(checkpoint, identity) if resume else None
    chunk = Chunk(max_steps, lambda state: _save(checkpoint, identity, state), previous, every)
    spec = Trial(**job["spec"])
    scale = (1.0, 0.1).index(job["length"])
    for split in ("train", "test"):
        with (data / f"{split}.npz").open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != design[split]:
                raise ValueError(f"changed {split} data")
    with np.load(data / "train.npz", allow_pickle=False) as train:
        constants = tuple(map(float, train["constants"]))
        virtual = (
            train[f"virtual{scale}"]
            if spec.pde_weight or spec.boundary_weight or spec.inventory_weight
            else np.empty(0)
        )
        x, y = (
            (train[f"x{scale}"], train[f"y{scale}"])
            if spec.data_weight
            else (np.empty(0), np.empty(0))
        )
    arrays, details = fit(spec, virtual, x, y, constants, device, chunk=chunk)
    completed = details.pop("completed_steps")
    result = progress(checkpoint, completed, spec.steps, details["elapsed_s"], units_per_hour)
    if not result["remaining_steps"]:
        publish(data, destination, identity, arrays, details, result)
    return result


def progress(
    checkpoint: Path, completed: int, steps: int, elapsed: float, units_per_hour: float | None
) -> dict:
    remaining = steps - completed
    seconds = elapsed * remaining / completed
    result = dict(
        completed_steps=completed,
        remaining_steps=remaining,
        training_s=elapsed,
        estimated_remaining_s=seconds,
        checkpoint_sha256=digest(checkpoint),
    )
    if units_per_hour is not None:
        result.update(
            units_per_hour=units_per_hour,
            estimated_units=elapsed * units_per_hour / 3600,
            estimated_remaining_units=seconds * units_per_hour / 3600,
        )
    return result


def publish(
    data: Path, destination: Path, identity: dict, arrays: dict, details: dict, result: dict
) -> None:
    from battery.tools.citations import balance_sources, citation_records
    from benchmarks.particle_report import evaluate, render

    job = identity["job"]
    spec = Trial(**job["spec"])
    scale = (1.0, 0.1).index(job["length"])
    with np.load(data / "train.npz", allow_pickle=False) as train:
        initial = float(train["initial"])
    with np.load(data / "test.npz", allow_pickle=False) as test:
        scores = score(arrays, initial, test, scale)
    # A crash during scoring, replay or publication can resume the final checkpoint.
    with TemporaryDirectory(dir=destination.parent) as root:
        stage = Path(root) / "result"
        stage.mkdir()
        path = stage / "operator-000.npz"
        np.savez_compressed(path, initial=initial, **arrays)
        trial = dict(
            spec=job["spec"],
            citations=citation_records("particle", *balance_sources(spec.method, spec.weights())),
            active_weights=spec.weights(),
            artifact=path.name,
            sha256=digest(path),
            scores=scores,
            **details,
        )
        report = dict(**identity, progress=result, trials=[trial])
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (stage / "index.html").write_text(render(evaluate(stage, data)), encoding="utf-8")
        stage.rename(destination)
