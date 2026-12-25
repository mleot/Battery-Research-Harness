"""Run one bounded queue job on a temporary Colab T4 and verify progress locally."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4
from zipfile import ZipFile, ZipInfo

import numpy as np

from battery.ml.particle_checkpoint import Snapshot
from benchmarks import particle_colab_fit
from benchmarks.particle_queue import scheduled
from benchmarks.particle_session import Disconnected, Managed
from benchmarks.particle_worker import (
    _identity,
    progress,
    publish,
    read_checkpoint,
    validate_progress,
)
from benchmarks.state_fit import digest
from scripts.colab_study import _check_balance

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "battery/__init__.py",
    "battery/ml/__init__.py",
    "battery/ml/balancing.py",
    "battery/ml/particle.py",
    "battery/ml/particle_training.py",
    "battery/ml/particle_adaptive.py",
    "battery/ml/particle_checkpoint.py",
    "benchmarks/particle_worker.py",
    "benchmarks/particle_queue.py",
    "benchmarks/particle_colab_fit.py",
    "benchmarks/state_fit.py",
)
PART = 4 * 1024 * 1024


def _hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _prepare(root: Path, data: Path, job: dict, design: dict) -> dict:
    """Upload one scale's active arrays only, regardless of other local NPZ entries."""
    # Never forward arbitrary local manifest annotations to a remote runtime.
    if (
        set(design)
        != {"version", "pybamm", "labels_per_scale", "virtual_per_scale", "train", "test", "cell03"}
        or design["version"] != "1.0"
        or not re.fullmatch(r"[0-9.]+", design["pybamm"])
        or any(
            type(design[key]) is not int or design[key] < 10000
            for key in ("labels_per_scale", "virtual_per_scale")
        )
        or (design["cell03"] is not None and not re.fullmatch("[a-f0-9]{64}", design["cell03"]))
    ):
        raise ValueError("unexpected particle archive metadata")
    for split in ("train", "test"):
        if _hash(data / f"{split}.npz") != design[split]:
            raise ValueError(f"changed {split} data")
    scale = (1.0, 0.1).index(job["length"])
    spec = job["spec"]
    arrays = {}
    with np.load(data / "train.npz", allow_pickle=False) as train:
        arrays["constants"] = train["constants"]
        if arrays["constants"].shape != (2,) or not np.all(arrays["constants"] > 0):
            raise ValueError("invalid training constants")
        for key, shape, use in (
            ("virtual", (design["virtual_per_scale"], 601), job["arm"] != "data"),
            ("x", (spec["labels"], 601), job["arm"] != "physics"),
            ("y", (spec["labels"], 21, 601), job["arm"] != "physics"),
        ):
            a = train[f"{key}{scale}"] if use else np.empty(0)
            if use and key != "virtual":
                a = a[: spec["labels"]]
            if use and (
                a.shape != shape or a.dtype != np.float32 or (key != "y" and a[:, 0].any())
            ):
                raise ValueError(f"invalid training array {key}")
            arrays[key] = a
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("nonfinite training data")
    bundle = root / "particle-train.npz"
    np.savez(bundle, **arrays)
    identity = _identity(job, design, "cpu")
    for key in ("runtime", "device", "torch"):
        identity.pop(key)
    identity["bundle_sha256"] = _hash(bundle)
    identity["remote_runner"] = digest(Path(particle_colab_fit.__file__))
    with ZipFile(root / "particle-code.zip", "w") as code:
        for filename in FILES:
            code.writestr(ZipInfo(filename), (ROOT / filename).read_bytes())
        code.writestr(ZipInfo("benchmarks/__init__.py"), b"")
        code.writestr(ZipInfo("contract.json"), json.dumps(identity, allow_nan=False))
    return identity


def _validate_tensors(state: Snapshot, arm: str, width: int) -> None:
    """Check the queue's fixed DeepONet/Adam layout without a GPU on the host."""
    values = state.tensors.copy()

    def check(key: str, shape: tuple[int, ...], dtype: str = "float32") -> np.ndarray:
        a = values.pop(key, None)
        if a is None or a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"unexpected remote tensor {key}")
        return a

    for name in ("a", "b"):
        check("model." + name, (1, 1, width))
    for name, inputs in (
        ("branch", 601),
        ("radial_in", width),
        ("radial_out", width),
        ("time_in", 2 * width),
        ("time_out", width),
    ):
        shape = (1, inputs, width)
        check("model." + name, shape)
        check(f"adam.{name}.exp_avg", shape)
        check(f"adam.{name}.exp_avg_sq", shape)
        if check(f"adam.{name}.step", ()).item() != state.completed:
            raise ValueError("inconsistent remote Adam step")
    if arm == "annealing":
        for name in ("initial", "previous", "factor"):
            check("policy." + name, (3,))
    check("rng.policy", (625,), "int64")
    # CUDA generator byte sizes depend on the installed PyTorch version.
    for name, active in (("rng.forcing", arm != "data"), ("rng.data", arm != "physics")):
        if active:
            a = values.pop(name, None)
            if a is None or a.ndim != 1 or a.dtype != np.uint8 or a.size == 0:
                raise ValueError(f"invalid remote generator {name}")
    if values:
        raise ValueError("unexpected remote checkpoint fields")


def _verify(path: Path, contract: dict) -> tuple[dict, Snapshot]:
    identity, state = read_checkpoint(path)
    if {k: v for k, v in identity.items() if k not in ("runtime", "device", "torch")} != contract:
        raise ValueError("changed Colab sources, inputs or schedule")
    runtime = identity["runtime"]
    if (
        "T4" not in identity["device"]
        or not runtime["cuda"]
        or not runtime["deterministic"]
        or runtime["threads"] != 1
        or runtime["cublas"] != ":4096:8"
        or not identity["torch"]
    ):
        raise ValueError("unexpected Colab runtime")
    spec = contract["job"]["spec"]
    validate_progress(state, spec)
    _validate_tensors(state, contract["job"]["arm"], spec["width"])
    return identity, state


def _session(
    root: Path,
    checkpoint: Path,
    contract: dict,
    previous: Snapshot | None,
    limit: int,
    sync: int,
    seconds: int,
    managed: Managed | None = None,
) -> tuple[dict, Snapshot]:
    """Stop only our named runtime, even if startup, upload or verification fails."""
    session = "particle-" + uuid4().hex[:12]
    script = Path(particle_colab_fit.__file__)
    if managed:
        from benchmarks.particle_gpu import build_script

        build_script(script, root / "profiled.py")
        script = root / "profiled.py"
        managed.begin(session, seconds)
    else:
        _check_balance()
    print(f"Session {session}. To stop manually, run colab stop -s {session}", flush=True)
    deadline = monotonic() + seconds

    def call(command: str, *args: str) -> None:
        if managed and command != "stop":
            managed.run(command, args, deadline)
            return
        remaining = deadline - monotonic()
        if command != "stop" and remaining <= 0:
            raise TimeoutError("Colab session time limit reached")
        subprocess.run(
            ["colab", command, "-s", session, *args],
            check=True,
            stdin=subprocess.DEVNULL,
            timeout=90 if command == "stop" else min(remaining, 600 if command == "exec" else 180),
        )

    code = root / "particle-code.zip"
    prior = digest(checkpoint) if previous else "new"
    completed = previous.completed if previous else 0
    target = min(contract["job"]["spec"]["steps"], completed + limit)
    try:
        call("new", "--gpu", "T4")
        call("upload", str(code), code.name)
        if previous:
            call("upload", str(checkpoint), "particle.checkpoint")
        with (root / "particle-train.npz").open("rb") as stream:
            index = 0
            part = root / "upload.bin"
            while block := stream.read(PART):
                part.write_bytes(block)
                call("upload", str(part), f"particle-train.part{index:05d}")
                index += 1
        while completed < target:
            steps = min(sync, target - completed)
            if managed:
                managed.issue(steps, completed, deadline)
            interrupted = False
            try:
                call(
                    "exec",
                    "--timeout",
                    "600",
                    "--env",
                    f"PARTICLE_CODE={digest(code)}",
                    "--env",
                    f"PARTICLE_TRAIN={contract['bundle_sha256']}",
                    "--env",
                    f"PARTICLE_PRIOR={prior}",
                    "--env",
                    f"PARTICLE_STEPS={steps}",
                    "-f",
                    str(script),
                )
            except Disconnected:
                # An interrupted command may already have saved its result. Only
                # download, never send an ambiguous update a second time.
                interrupted = True
            incoming = root / "incoming.checkpoint"
            try:
                call("download", "particle.checkpoint", str(incoming))
            except CalledProcessError as exc:
                missing = (
                    "[colab] Download failed: File or directory not found: particle.checkpoint"
                )
                if interrupted and prior == "new" and missing in str(exc.stdout).splitlines():
                    raise Disconnected("no first checkpoint") from exc
                raise
            if interrupted and digest(incoming) == prior:
                raise Disconnected("remote still at prior checkpoint")
            identity, state = _verify(incoming, contract)
            if state.completed != completed + steps:
                raise ValueError("unexpected remote update count")
            if previous:
                expected, _ = read_checkpoint(checkpoint)
                if (
                    identity != expected
                    or state.elapsed_s < previous.elapsed_s
                    or state.history[: len(previous.history)] != previous.history
                ):
                    raise ValueError("remote runtime or recorded history changed")
            os.replace(incoming, checkpoint)
            prior = digest(checkpoint)
            if managed:
                managed.saved(
                    state.completed,
                    steps,
                    prior,
                    state.elapsed_s - (previous.elapsed_s if previous else 0),
                )
            previous = state
            completed = state.completed
            print(f"Saved {completed} updates locally, SHA-256 {prior}", flush=True)
        return identity, state
    finally:
        call("stop")
        if managed:
            managed.finish()


def launch(
    data: Path,
    out: Path,
    index: int,
    *,
    max_steps: int,
    resume: bool = False,
    sync_every: int = 500,
    max_seconds: int = 900,
    execute: bool = False,
    expected_completed: int | None = None,
    managed: Managed | None = None,
) -> dict:
    if any(
        type(v) is not int or not 1 <= v <= upper
        for v, upper in ((max_steps, 100_000), (sync_every, 1000), (max_seconds, 3600))
    ):
        raise ValueError("invalid Colab update, synchronization or session time limit")
    with (
        scheduled(data, out, index) as (job, design, destination, checkpoint),
        TemporaryDirectory(dir=out) as temp,
    ):
        if checkpoint.exists() != resume:
            raise ValueError("use --resume only for an existing checkpoint")
        root = Path(temp)
        identity = contract = _prepare(root, data, job, design)
        state = None
        if resume:
            identity, state = _verify(checkpoint, contract)
        completed = state.completed if state else 0
        # Scheduler progress is observed outside this lock. A scoring retry
        # must never allocate a session after a checkpoint rollback.
        if expected_completed is not None and completed != expected_completed:
            raise ValueError("queue progress changed before dispatch")
        total = job["spec"]["steps"]
        if not execute:
            return dict(
                arm=job["arm"],
                remaining_steps=total - completed,
                next_steps=min(total - completed, max_steps),
                max_seconds=max_seconds,
                training_bytes=(root / "particle-train.npz").stat().st_size,
                bundle_sha256=contract["bundle_sha256"],
                allocated=False,
            )
        if completed < total:
            identity, state = _session(
                root, checkpoint, contract, state, max_steps, sync_every, max_seconds, managed
            )
        assert state is not None
        result = progress(checkpoint, state.completed, total, state.elapsed_s, None)
        if state.completed == total:
            arrays = {
                k.removeprefix("model."): v
                for k, v in state.tensors.items()
                if k.startswith("model.")
            }
            details = dict(
                elapsed_s=state.elapsed_s,
                history=state.history,
                parameters=sum(v.size for k, v in state.tensors.items() if k.endswith(".exp_avg")),
            )
            publish(data, destination, identity, arrays, details, result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--job", type=int, required=True, dest="index")
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--sync-every", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="allow one temporary T4, otherwise stage locally only",
    )
    print(json.dumps(launch(**vars(parser.parse_args())), allow_nan=False))
