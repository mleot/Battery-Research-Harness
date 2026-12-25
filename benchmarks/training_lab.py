"""Queue matched SPMe experiments. Training and local inspection can run separately."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from battery.ml.hybrid_study import ARCHITECTURES, METHODS, Trial
from battery.ml.operator_zoo import ORIGINAL
from benchmarks.condition_train import run_colab
from benchmarks.lab_fit import sources, worker
from benchmarks.state_fit import digest

SOURCE = Path(__file__).resolve().parents[1] / "battery/ml"
LABELED = ("x", "z", "salt", "base", "gradient", "voltage")
OPERATORS = ("mass", "step", "start", "end", "left")


def schedule(base: Trial, preset: str) -> list[Trial]:
    """Change one factor at a time, or explicitly request a full cross product."""
    if preset == "single":
        return [base]
    seeds = (base.seed, base.seed + 14, base.seed + 26)
    if preset == "replicated":
        return [trial for seed in seeds for trial in schedule(replace(base, seed=seed), "pilot")]
    if preset == "scale":
        if (base.labels, base.width) != (8, 48):
            raise ValueError("scale fixes label counts at 8/64 and widths at 48/96")
        return [
            replace(base, labels=n, width=w, seed=s, method=m)
            for n, w, s, m in product((8, 64), (48, 96), seeds, ("fixed", "gradnorm"))
        ]
    if preset == "families":
        return [replace(base, architecture=a) for a in ARCHITECTURES]
    if preset == "cross":
        return [replace(base, architecture=a, method=m) for a, m in product(ARCHITECTURES, METHODS)]
    if preset != "pilot":
        raise ValueError("unknown schedule")
    controls = [replace(base, mode=m) for m in ("physics", "data")]
    methods = [replace(base, method=m) for m in METHODS]
    models = [replace(base, architecture=a) for a in ORIGINAL if a != base.architecture]
    return controls + methods + models


def prepare(data: Path, out: Path, trials: list[Trial]) -> dict:
    if not trials or len(set(trials)) != len(trials):
        raise ValueError("require distinct trials")
    split = json.loads((data / "design.json").read_text())
    if any(digest(data / f"{k}.npz") != split[k] for k in ("train", "validation", "test")):
        raise ValueError("changed experiment archive")
    if len({split[k] for k in ("train", "validation", "test")}) != 3:
        raise ValueError("reused split archive")
    n = max(t.labels for t in trials)
    v = max(t.virtual for t in trials)
    with np.load(data / "train.npz", allow_pickle=False) as a:
        arrays = {k: a[k] for k in OPERATORS}
        arrays.update({k: a[k][:n] for k in LABELED})
        arrays.update({k: a[k][:v] for k in ("virtual_x", "virtual_z")})
    if any(len(arrays[k]) != n for k in LABELED) or any(
        len(arrays[k]) != v for k in ("virtual_x", "virtual_z")
    ):
        raise ValueError("schedule exceeds available labeled or virtual profiles")
    if any(not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("nonfinite training inputs")
    design = dict(
        version=1, splits=split, sources=sources(SOURCE), trials=list(map(asdict, trials))
    )
    out.mkdir(parents=True)
    np.savez_compressed(out / "train.npz", design=np.array(json.dumps(design)), **arrays)
    design["bundle"] = digest(out / "train.npz")
    (out / "schedule.json").write_text(json.dumps(design, indent=2) + "\n")
    return design


def launch(out: Path, remote: bool) -> None:
    plan = json.loads((out / "schedule.json").read_text())
    expected = plan["bundle"]
    output = out / "weights.npz"
    if output.exists():
        raise FileExistsError(output)
    if digest(out / "train.npz") != expected or sources(SOURCE) != plan["sources"]:
        raise ValueError("changed inputs or trainer")
    with np.load(out / "train.npz", allow_pickle=False) as a:
        if json.loads(str(a["design"])) != {k: v for k, v in plan.items() if k != "bundle"}:
            raise ValueError("schedule does not match training bundle")
    if remote:
        run_colab(out, expected, "lab", output)
    else:
        worker(out, expected, "cpu")
    with np.load(output, allow_pickle=False) as a:
        meta = json.loads(str(a["metadata"]))
    if meta["bundle"] != expected or len(meta["results"]) != len(plan["trials"]):
        raise ValueError("incomplete or mismatched worker output")
    (out / "weights.sha256").write_text(digest(output) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--preset",
        choices=["pilot", "replicated", "scale", "cross", "families", "single"],
        default="pilot",
    )
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="deeponet")
    parser.add_argument("--method", choices=METHODS, default="fixed")
    parser.add_argument("--mode", choices=("data", "physics", "hybrid"), default="hybrid")
    for k in (
        "steps",
        "labels",
        "width",
        "virtual",
        "batch_size",
        "seed",
        "record_every",
        "learning_rate",
        "pde",
        "salt",
        "voltage",
        "flux",
        "voltage_slope",
    ):
        default = getattr(Trial(), k)
        parser.add_argument("--" + k.replace("_", "-"), type=type(default), default=default)
    parser.add_argument(
        "--measured",
        type=Path,
        help="local Chen Maccor directory for a separate calibrated reference",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="queue without allocating compute")
    action.add_argument("--resume", action="store_true", help="launch a previously prepared queue")
    action.add_argument(
        "--inspect", action="store_true", help="score completed queue without training"
    )
    parser.add_argument(
        "--colab", action="store_true", help="use one named T4 and release after download"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.inspect:
        if not args.resume:
            config = Trial(**{k: getattr(args, k) for k in asdict(Trial())})
            if args.preset != "single" and (
                args.method != "fixed" or args.mode != "hybrid" or args.architecture != "deeponet"
            ):
                parser.error("use --preset single for a specific method, architecture or mode")
            trials = schedule(config, args.preset)
            prepare(args.data, args.out, trials)
            print("Queued", len(trials), "runs in", args.out, flush=True)
            if args.plan:
                return
        launch(args.out, args.colab)
    from benchmarks.lab_report import report

    report(args.data, args.out, args.measured)


if __name__ == "__main__":
    main()
