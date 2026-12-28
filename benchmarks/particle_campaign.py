"""Run a finite, restartable particle comparison. Read-only unless --execute is given."""

import argparse
import json
import math
from pathlib import Path
from time import sleep

from benchmarks.particle_colab import launch
from benchmarks.particle_schedule import Budget, add_limits, execution_budget, schedule
from benchmarks.particle_session import Disconnected, Managed


def validate_limits(reserve: float, budget: Budget) -> None:
    if not math.isfinite(reserve) or reserve < 1 or budget.session_seconds < 300:
        raise ValueError(
            "require reserve of at least 1 compute unit and at least 300 session seconds"
        )


def campaign(
    data: Path,
    out: Path,
    order: tuple[int, ...],
    budget: Budget,
    journal: Path,
    reserve: float = 10.0,
) -> dict:
    """Never grant fresh budget after an ambiguous step. Each session counts on reservation."""
    validate_limits(reserve, budget)

    def progress() -> list[dict]:
        return schedule(data, out, order)["progress"]

    if journal.resolve().is_relative_to(out.resolve()) and journal.suffix != ".jsonl":
        raise ValueError("use a .jsonl journal separate from queue artifacts")
    rows = progress()
    run = Managed(journal, reserve, budget.steps)
    run.log(
        "start",
        progress=rows,
        session_limit=budget.sessions,
        step_limit=budget.steps,
        reserve=reserve,
        seconds=budget.session_seconds,
    )
    while True:
        row = next((r for r in rows if r["stage"] != "scored"), None)
        if row is None or (
            row["remaining"] and (run.sessions >= budget.sessions or not run.remaining)
        ):
            break
        run.index = row["index"]
        count = min(row["remaining"], 100000, run.remaining)
        prior = row["completed"]
        restart = False
        try:
            launch(
                data,
                out,
                run.index,
                max_steps=max(1, count),
                resume=prior > 0,
                expected_completed=prior,
                sync_every=1000,
                max_seconds=budget.session_seconds,
                managed=run,
                execute=True,
            )
        except Disconnected as exc:
            # launch's finally already stopped and checked the named runtime.
            # Any failure of that cleanup propagates instead of reaching here.
            run.log("rotate", reason=str(exc))
            restart = True
        except Exception as exc:
            run.log("failed", reason=type(exc).__name__)
            raise
        rows = progress()
        current = next(r for r in rows if r["index"] == run.index)
        if not prior <= current["completed"] <= prior + count:
            raise RuntimeError("unexpected progress after session")
        if not restart and (
            current["completed"] != prior + count
            or (not current["remaining"] and current["stage"] != "scored")
        ):
            raise RuntimeError("uncommitted worker progress")
        if restart and run.sessions < budget.sessions and run.remaining:
            sleep(15)
    result = dict(
        sessions=run.sessions,
        issued=budget.steps - run.remaining,
        complete=all(r["stage"] == "scored" for r in rows),
        progress=rows,
    )
    run.log("end", **result)
    return result


def summary(path: Path) -> dict:
    """Summarize committed observations. Unreleased sessions have unknown final cost."""
    records = [
        json.loads(line)
        for line in path.read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]
    result = {}
    for row in records:
        if row["event"] != "reserved" and row["session"] not in result:
            continue
        if row["event"] == "reserved":
            result[row["session"]] = dict(
                job=row["job"],
                updates=0,
                issued=0,
                training_s=0.0,
                chunk_wall_s=0.0,
                observed_units=None,
                gpu_samples=0,
                gpu_total=0.0,
                peak_used_mib=None,
                peak_gpu_pct=None,
                total_mib=None,
            )
        s = result[row["session"]]
        if row["event"] == "issued":
            s["issued"] += row["steps"]
        if row["event"] == "released":
            s["observed_units"] = row["observed_units"]
            s["duration_s"] = row["duration_s"]
        if row["event"] == "checkpoint":
            s["updates"] += row["steps"]
            s["training_s"] += row["training_s"]
            s["chunk_wall_s"] += row["wall_s"]
            gpu = row["gpu"]
            if gpu and gpu["status"] == "ok":
                s["gpu_samples"] += gpu["samples"]
                s["gpu_total"] += gpu["samples"] * gpu["mean_gpu_pct"]
                s["peak_gpu_pct"] = max(s["peak_gpu_pct"] or 0, gpu["peak_gpu_pct"])
                s["total_mib"] = gpu["total_mib"]
                s["peak_used_mib"] = max(s["peak_used_mib"] or 0, gpu["peak_used_mib"])
    for s in result.values():
        total = s.pop("gpu_total")
        s["mean_gpu_pct"] = total / s["gpu_samples"] if s["gpu_samples"] else None
        s["updates_per_s"] = s["updates"] / s["chunk_wall_s"] if s["updates"] else None
        s["units_per_1000"] = (
            1000 * s["observed_units"] / s["updates"]
            if s["updates"] and s["observed_units"] is not None
            else None
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--order", type=int, nargs="+", required=True)
    add_limits(parser)
    parser.add_argument("--journal", type=Path)
    parser.add_argument(
        "--reserve",
        type=float,
        default=10.0,
        help="Minimum compute unit balance before launch (default 10, minimum 1). Sessions require 300–3600 seconds.",
    )
    args = parser.parse_args()
    if args.execute and not args.journal:
        parser.error("execution requires --journal")
    budget = execution_budget(parser, args)
    if budget:
        try:
            validate_limits(args.reserve, budget)
        except ValueError as exc:
            parser.error(str(exc))
        budget.announce()
    order = tuple(args.order)
    result = (
        campaign(args.data, args.out, order, budget, args.journal, args.reserve)
        if budget
        else schedule(args.data, args.out, order)
    )
    if args.journal:
        result["telemetry"] = summary(args.journal)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
