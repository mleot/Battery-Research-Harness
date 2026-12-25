"""Stage a large particle comparison. Execute one indexed job at a time on CPU or CUDA."""

import argparse
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import torch

from battery.ml.particle_adaptive import Trial
from benchmarks.particle_adaptive import run
from benchmarks.particle_report import evaluate, render
from benchmarks.state_fit import digest


def jobs() -> list[dict]:
    """Use the same training code for a cost probe and the long comparisons."""
    rows = []
    for length, steps in ((0.1, 20), (1.0, 100_000), (0.1, 500_000)):
        base = Trial(
            labels=10_000,
            width=200,
            points=5000,
            steps=steps,
            record_every=max(1, steps // 100),
        )
        arms = {
            "annealing": replace(base, method="annealing"),
            "fixed": base,
            "data": replace(base, pde_weight=0, boundary_weight=0),
            "physics": replace(base, data_weight=0),
        }
        for name, spec in arms.items():
            if steps == 20 and name != "annealing":
                continue
            rows.append(dict(length=length, arm=name, probe=steps == 20, spec=asdict(spec)))
    return rows


def plan(data: Path, out: Path) -> None:
    design = json.loads((data / "design.json").read_text())
    if design["labels_per_scale"] < 10_000 or design["virtual_per_scale"] < 10_000:
        raise ValueError("need 10,000 labels and virtual drives per scale")
    if any(digest(data / f"{k}.npz") != design[k] for k in ("train", "test")):
        raise ValueError("changed particle archive")
    out.mkdir(parents=True)
    (out / "queue.json").write_text(json.dumps(dict(design=design, jobs=jobs()), indent=2) + "\n")


@contextmanager
def scheduled(data: Path, out: Path, index: int) -> Iterator[tuple[dict, dict, Path, Path]]:
    # POSIX workers share one writer. Closing the descriptor releases the lock even on a crash.
    with (out / "queue.json").open() as schedule:
        if os.name == "posix":
            import fcntl

            fcntl.flock(schedule, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = json.load(schedule)
        if (
            queue["design"] != json.loads((data / "design.json").read_text())
            or queue["jobs"] != jobs()
        ):
            raise ValueError("changed dataset or schedule")
        if not 0 <= index < len(queue["jobs"]):
            raise ValueError("invalid job index")
        job = queue["jobs"][index]
        destination = out / f"job-{index:02d}"
        checkpoint = out / f"job-{index:02d}.checkpoint"
        if checkpoint.is_symlink():
            raise ValueError("unexpected checkpoint link")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        yield job, queue["design"], destination, checkpoint


def launch(
    data: Path,
    out: Path,
    index: int,
    device: str,
    *,
    max_steps: int | None = None,
    resume: bool = False,
    every: int = 500,
    units_per_hour: float | None = None,
) -> None:
    with scheduled(data, out, index) as (job, design, destination, checkpoint):
        if max_steps is None and (resume or units_per_hour is not None or every != 500):
            raise ValueError("use --max-steps with checkpoint options")
        if max_steps is not None:
            from benchmarks.particle_worker import work

            result = work(
                data,
                destination,
                checkpoint,
                job,
                design,
                device,
                resume=resume,
                max_steps=max_steps,
                every=every,
                units_per_hour=units_per_hour,
            )
            print(json.dumps(result, allow_nan=False))
            return
        if checkpoint.exists():
            raise FileExistsError("use --resume and --max-steps for existing progress")
        report = run(data, destination, job["length"], [Trial(**job["spec"])], device)
        (destination / "index.html").write_text(render(evaluate(destination, data)))
        print(job["arm"], "probe" if job["probe"] else "fit", report["trials"][0]["elapsed_s"], "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--job", type=int)
    parser.add_argument(
        "--max-steps", type=int, help="stop after this many new updates and checkpoint"
    )
    parser.add_argument("--resume", action="store_true", help="require a matching checkpoint")
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--units-per-hour", type=float, help="optional compute rate for estimates")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.plan:
        if (
            args.resume
            or args.max_steps is not None
            or args.units_per_hour is not None
            or args.checkpoint_every != 500
        ):
            parser.error("checkpoint options require --job")
        plan(args.data, args.out)
    else:
        if args.max_steps is not None:
            if args.device == "cuda":
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
        launch(
            args.data,
            args.out,
            args.job,
            args.device,
            max_steps=args.max_steps,
            resume=args.resume,
            every=args.checkpoint_every,
            units_per_hour=args.units_per_hour,
        )
