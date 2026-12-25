"""Stage a large particle comparison. Execute one indexed job at a time on CPU or CUDA."""

import argparse
import json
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


def launch(data: Path, out: Path, index: int, device: str) -> None:
    queue = json.loads((out / "queue.json").read_text())
    if queue["design"] != json.loads((data / "design.json").read_text()) or queue["jobs"] != jobs():
        raise ValueError("changed dataset or schedule")
    if not 0 <= index < len(queue["jobs"]):
        raise ValueError("invalid job index")
    job = queue["jobs"][index]
    destination = out / f"job-{index:02d}"
    if destination.exists():
        raise FileExistsError(destination)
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
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.plan:
        plan(args.data, args.out)
    else:
        launch(args.data, args.out, args.job, args.device)
