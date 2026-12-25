"""Inspect the long particle queue, or dispatch an explicitly bounded sequence on Colab."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from benchmarks.particle_colab import launch
from benchmarks.particle_queue import jobs
from benchmarks.particle_worker import read_checkpoint, validate_progress
from benchmarks.state_fit import digest

# Within each smoothness regime establish both single-source controls first.
ORDER = (4, 3, 2, 1, 8, 7, 6, 5)


@dataclass(frozen=True)
class Budget:
    sessions: int
    steps: int
    session_seconds: int

    def __post_init__(self) -> None:
        for value in (self.sessions, self.steps, self.session_seconds):
            if type(value) is not int or value < 1:
                raise ValueError("positive integer budget required")
        if self.session_seconds > 3600:
            raise ValueError("each T4 session can run commands for up to 3600 seconds")


def inspect_job(out: Path, index: int, design: dict) -> dict:
    """Read progress atomically. A complete checkpoint alone is still awaiting scoring."""
    job = jobs()[index]
    total = job["spec"]["steps"]
    checkpoint = out / f"job-{index:02d}.checkpoint"
    result = out / f"job-{index:02d}"
    if result.is_symlink() or checkpoint.is_symlink():
        raise ValueError("unexpected progress link")
    completed = 0
    elapsed = 0.0
    stage = "queued"
    if checkpoint.exists():
        identity, state = read_checkpoint(checkpoint)
        if (
            identity["job"] != job
            or identity["design"] != design
            or "T4" not in identity["device"]
            or not identity.get("bundle_sha256")
        ):
            raise ValueError("expected a matching T4 checkpoint")
        validate_progress(state, job["spec"])
        completed = state.completed
        elapsed = state.elapsed_s
        stage = "score" if completed == total else "resume"
    if result.exists():
        if completed != total:
            raise ValueError("missing final checkpoint")
        for name in ("report.json", "operator-000.npz", "index.html"):
            path = result / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("incomplete or linked result")
        report = json.loads((result / "report.json").read_text())
        if (
            report["job"] != job
            or report["design"] != design
            or report["progress"]["completed_steps"] != total
            or report["progress"]["checkpoint_sha256"] != digest(checkpoint)
            or len(report["trials"]) != 1
            or report["trials"][0]["artifact"] != "operator-000.npz"
            or report["trials"][0]["history"] != state.history
            or report["trials"][0]["spec"] != job["spec"]
            or not {"application", "validation", "groups"}.issubset(
                report["trials"][0].get("scores", {})
            )
            or report["trials"][0]["sha256"] != digest(result / "operator-000.npz")
        ):
            raise ValueError("inconsistent published result")
        model = {
            k.removeprefix("model."): v for k, v in state.tensors.items() if k.startswith("model.")
        }
        with np.load(result / "operator-000.npz", allow_pickle=False) as saved:
            if (
                not model
                or set(saved.files) != set(model) | {"initial"}
                or any(not np.array_equal(saved[k], v) for k, v in model.items())
            ):
                raise ValueError("published weights differ from the final checkpoint")
        stage = "scored"
    return dict(
        index=index,
        arm=job["arm"],
        length=job["length"],
        stage=stage,
        completed=completed,
        remaining=total - completed,
        training_s=elapsed,
    )


def schedule(
    data: Path, out: Path, order: tuple[int, ...] = ORDER, *, budget: Budget | None = None
) -> dict:
    """Omitting the budget is a read-only status query, including during live training.

    The verified worker owns the queue lock while fitting. Propagate every failure
    so an interruption or an unverifiable transfer never triggers another allocation.
    """
    if (
        not order
        or any(type(n) is not int or n not in ORDER for n in order)
        or len(set(order)) != len(order)
    ):
        raise ValueError("specify distinct long-job indices from 1 to 8")
    design = json.loads((data / "design.json").read_text())
    manifest = json.loads((out / "queue.json").read_text())
    if manifest != dict(design=design, jobs=jobs()):
        raise ValueError("changed queue or dataset manifest")
    rows = [inspect_job(out, n, design) for n in order]
    sessions = updates = 0
    if budget:
        for i, row in enumerate(rows):
            if row["stage"] == "scored":
                continue
            while row["stage"] != "scored":
                count = min(row["remaining"], budget.steps - updates, 100000)
                if row["remaining"] and (sessions >= budget.sessions or count <= 0):
                    break
                launch(
                    data,
                    out,
                    row["index"],
                    max_steps=max(1, count),
                    expected_completed=row["completed"],
                    resume=row["completed"] > 0,
                    sync_every=1000,
                    max_seconds=budget.session_seconds,
                    execute=True,
                )
                sessions += int(count > 0)
                updates += count
                new = inspect_job(out, row["index"], design)
                if new["completed"] != row["completed"] + count or (
                    new["remaining"] == 0 and new["stage"] != "scored"
                ):
                    raise RuntimeError("worker did not commit the requested progress")
                rows[i] = row = new
            if row["stage"] != "scored":
                break
    return dict(
        order=order,
        budget=asdict(budget) if budget else None,
        sessions=sessions,
        updates=updates,
        progress=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--order", nargs="+", type=int, default=ORDER)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--sessions", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--session-seconds", type=int)
    args = parser.parse_args()
    limits = (args.sessions, args.steps, args.session_seconds)
    if args.execute and None in limits:
        parser.error("execution requires --sessions, --steps and --session-seconds")
    if not args.execute and any(v is not None for v in limits):
        parser.error("budget options require --execute")
    budget = Budget(*limits) if args.execute else None
    print(
        json.dumps(
            schedule(args.data, args.out, tuple(args.order), budget=budget),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
