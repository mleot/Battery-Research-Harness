"""Select by Gaussian validation error, then score every arm on local holdouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.particle import SCALE, application_currents, operator_field, surface_nmapes
from battery.tools.citations import citation_records
from benchmarks.state_fit import digest


def _scores(
    model: dict[str, np.ndarray], initial: float, test: dict[str, np.ndarray], name: str
) -> np.ndarray:
    predicted = operator_field(model, initial, test[name], np.array([1.0]))[:, :, 0]
    return surface_nmapes(predicted, test[name + "_field"][:, -1]).mean(axis=1)


def _summary(values: np.ndarray) -> dict:
    return dict(median=float(np.median(values)), by_seed=values.tolist())


def evaluate(root: Path, time_control: bool = False) -> dict:
    design = json.loads((root / "design.json").read_text())
    for name in ("train", "test"):
        if digest(root / f"{name}.npz") != design[name]:
            raise ValueError(f"changed {name} data")
    operators = root / ("control.npz" if time_control else "operators.npz")
    export = root / ("control-particle.npz" if time_control else "particle.npz")
    with np.load(operators, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        source = Path(__file__).resolve().parents[1] / "battery/ml/particle_training.py"
        if metadata["train"] != design["train"] or metadata["source"] != digest(source):
            raise ValueError("unexpected training data or code")
        initial = float(archive["initial"])
        weights = {k: archive[k] for k in archive if "." in k}
    with np.load(root / "test.npz", allow_pickle=False) as archive:
        test = dict(archive)
    output = {"initial": np.array(initial)}
    results = []
    comparisons = []
    for i, run in enumerate(metadata["runs"], start=int(time_control)):
        model = {k.split(".")[1]: v for k, v in weights.items() if k.startswith(f"{i}.")}
        arms = run["arms"]
        seeds = run["spec"]["seeds"]
        shape = (len(seeds), len(arms))
        validation = _scores(model, initial, test, f"id{i}").reshape(shape)
        with np.load(root / "train.npz", allow_pickle=False) as train:
            training_x = train[f"x{i}"][:16]
            training_ref = initial + SCALE * train[f"y{i}"][:16, -1]
        training_pred = operator_field(model, initial, training_x, np.array([1.0]))[:, :, 0]
        train_errors = surface_nmapes(training_pred, training_ref).reshape(*shape, -1)
        selected = {}
        for n in run["spec"]["counts"]:
            candidates = [
                j for j, (mode, count, _) in enumerate(arms) if mode == "hybrid" and count == n
            ]
            selected[n] = min(candidates, key=lambda j: (np.median(validation[:, j]), arms[j][2]))
        # Export only the full-budget triplet. Neither application nor measured currents
        # are used to decide which weights ship.
        for j, (mode, n, w) in enumerate(arms):
            if (mode == "physics" or n == max(selected)) and (mode != "hybrid" or selected[n] == j):
                for key, values in model.items():
                    output[f"{i}.{mode}.{key}"] = values[j :: len(arms)]
                output[f"{i}.{mode}.weight"] = np.array(w)
        groups = {
            name: _scores(model, initial, test, name).reshape(shape)
            for name in application_currents()
        }
        ood = np.mean(list(groups.values()), axis=0)
        if "cell03" in test:
            groups["cell03"] = _scores(model, initial, test, "cell03").reshape(shape)
        length = (1.0, 0.1)[i]
        for j, (mode, count, weight) in enumerate(arms):
            results.append(
                dict(
                    length=length,
                    mode=mode,
                    labels=count,
                    data_weight=weight,
                    training=_summary(train_errors[:, j, :count].mean(axis=1)) if count else None,
                    validation=_summary(validation[:, j]),
                    ood=_summary(ood[:, j]),
                    groups={name: _summary(values[:, j]) for name, values in groups.items()},
                )
            )
        median = np.median(ood, axis=0)
        for n, j in selected.items():
            baseline = arms.index(["data", n, 1.0])
            comparisons.append(
                dict(
                    length=length,
                    labels=n,
                    weight=arms[j][2],
                    data=median[baseline],
                    physics=median[0],
                    hybrid=median[j],
                    beats_both=bool(median[j] < min(median[baseline], median[0])),
                )
            )
    np.savez_compressed(export, **output)
    report = dict(
        citations=citation_records("particle"),
        design=design,
        training=metadata,
        operators=digest(operators),
        export=digest(export),
        metric="mean surface NMAPE (%) per seed",
        comparisons=comparisons,
        results=results,
    )
    (root / ("control-report.json" if time_control else "report.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--time-control", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.time_control)["comparisons"], indent=2))
