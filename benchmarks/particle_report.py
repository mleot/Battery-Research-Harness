"""Replay an adaptive particle report into a standalone, offline HTML inspector."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.particle import application_currents, operator_field, surface_nmapes
from benchmarks.state_fit import digest


def evaluate(root: Path, data: Path) -> dict:
    """Verify archived data and operators, then replay every scored holdout without fitting."""
    report = json.loads((root / "report.json").read_text())
    if report["version"] != "1.0" or not report["trials"]:
        raise ValueError("expected a nonempty particle_adaptive report")
    design = json.loads((data / "design.json").read_text())
    if report["design"] != design:
        raise ValueError("report belongs to a different experiment")
    for name in ("train", "test"):
        if digest(data / f"{name}.npz") != design[name]:
            raise ValueError(f"changed {name} archive")
    with np.load(data / "train.npz", allow_pickle=False) as archive:
        initial = float(archive["initial"])
    validation = "id" + str((1.0, 0.1).index(report["length"]))
    groups = (*application_currents(), validation)
    profiles = []
    with np.load(data / "test.npz", allow_pickle=False) as archive:
        for name in groups:
            inputs = archive[name]
            surface = archive[name + "_field"][:, -1]
            for j, (drive, ref) in enumerate(zip(inputs, surface, strict=True)):
                profiles.append(dict(group=name, number=j + 1, current=drive, reference=ref))
    for i, trial in enumerate(report["trials"]):
        name = f"operator-{i:03d}.npz"
        if trial["artifact"] != name or digest(root / name) != trial["sha256"]:
            raise ValueError(f"changed operator {i}")
        with np.load(root / name, allow_pickle=False) as archive:
            model = dict(archive)
        if float(model.pop("initial")) != initial:
            raise ValueError("operator start concentration changed")
        if model["branch"].shape != (1, 601, trial["spec"]["width"]):
            raise ValueError("unexpected particle branch shape")
        traces = []
        scores = trial["scores"]
        for group in groups:
            rows = [p for p in profiles if p["group"] == group]
            currents = np.stack([p["current"] for p in rows])
            target = np.stack([p["reference"] for p in rows])
            prediction = operator_field(model, initial, currents, np.array([1.0]))[0, :, 0]
            errors = surface_nmapes(prediction, target)
            expected = scores["validation"] if group == validation else scores["groups"][group]
            if not np.isclose(errors.mean(), expected, rtol=1e-5, atol=1e-7):
                raise ValueError(f"surface scores disagree for {name}, group {group}")
            for line, value in zip(prediction, errors, strict=True):
                traces.append(dict(prediction=line.round(5).tolist(), error=float(value)))
        if not np.isclose(
            np.mean([scores["groups"][g] for g in groups[:-1]]), scores["application"]
        ):
            raise ValueError("inconsistent application average")
        if not trial["history"] or trial["history"][-1]["step"] != trial["spec"]["steps"] - 1:
            raise ValueError("training history is incomplete")
        trial["traces"] = traces
    for profile in profiles:
        profile["current"] = profile["current"].astype(float).round(7).tolist()
        profile["reference"] = profile["reference"].round(5).tolist()
    return dict(**report, profiles=profiles)


def render(record: dict) -> str:
    template = Path(__file__).with_name("particle_inspector.html").read_text()
    if template.count("__PARTICLE_JSON__") != 1:
        raise ValueError("invalid particle inspector template")
    payload = json.dumps(record, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__PARTICLE_JSON__", payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="particle_adaptive output directory")
    parser.add_argument("--data", type=Path, default=Path("examples/generated/particle-study"))
    args = parser.parse_args()
    path = args.root / "index.html"
    path.write_text(render(evaluate(args.root, args.data)), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
