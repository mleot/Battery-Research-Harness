"""Compare matched SPMe architectures and balancing policies on validation data."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, fields
from math import isfinite

import numpy as np

from battery.ml.hybrid_study import Trial
from battery.ml.operator_zoo import ARCHITECTURES
from battery.ml.study_metrics import Drive, frontier

ACCURACY = ("voltage_rmse_mv", "salt_rmse_mol_m3")
ERRORS = (*ACCURACY, "peak_mv", "max_inventory_error_mol_m3")
FRONTS = {
    "accuracy": ACCURACY,
    "accuracy_cost": (*ACCURACY, "elapsed_s"),
    "compact": (*ACCURACY, "parameters"),
    "extremes": (*ACCURACY, "peak_mv"),
    "inventory": (*ACCURACY, "max_inventory_error_mol_m3"),
}


def physical_path(drive: Drive) -> dict[str, list[float]]:
    """Isolate the linear electrolyte baseline with the same physical solid solution."""
    salt = 1 + drive.z
    voltage = drive.cell.voltage(drive.solid, salt, drive.current_a)
    if drive.solid.shape != (len(voltage), 12) or not np.isfinite(voltage).all():
        raise ValueError("invalid Chen2020 solid state or voltage baseline")
    # Six radial coordinates per electrode. The outer coordinate is the surface.
    return dict(
        baseline_voltage_v=voltage.tolist(),
        baseline_salt_mol_m3=(salt[:, 0] * 1000).tolist(),
        neg_surface_stoich=drive.solid[:, 5].tolist(),
        pos_surface_stoich=drive.solid[:, 11].tolist(),
    )


def _median(values: list[float]) -> float:
    if not np.isfinite(values).all() or min(values) < 0:
        raise ValueError("expected finite nonnegative comparison costs")
    return float(np.median(values))


def matched_groups(runs: Sequence[dict]) -> list[dict]:
    """Require a complete paired design. Test scores cannot influence any frontier."""
    by_pair = defaultdict(dict)
    common = None
    counts = {}
    seen = {}
    methods = set()
    seeds = set()
    for run in runs:
        config = asdict(Trial(**{f.name: run[f.name] for f in fields(Trial)}))
        name, method, seed = (config.pop(key) for key in ("architecture", "method", "seed"))
        if config["mode"] != "hybrid" or (common is not None and common != config):
            raise ValueError("unmatched hybrid settings")
        common = config
        if (
            type(run["parameters"]) is not int
            or run["parameters"] <= 0
            or counts.setdefault(name, run["parameters"]) != run["parameters"]
        ):
            raise ValueError("inconsistent parameter count")
        usage = run["labels_seen"], run["virtual_seen"]
        if (
            any(
                type(u) is not int
                or not 0 < u <= min(config[k], config["steps"] * config["batch_size"])
                for u, k in zip(usage, ("labels", "virtual"), strict=True)
            )
            or seen.setdefault(seed, usage) != usage
        ):
            raise ValueError("unmatched training profile counts")
        if seed in by_pair[name, method]:
            raise ValueError("duplicate architecture, method and seed")
        by_pair[name, method][seed] = run
        seeds.add(seed)
        methods.add(method)
    if not seeds:
        raise ValueError("no runs to compare")

    result = []
    for name in ARCHITECTURES:
        if not any(key[0] == name for key in by_pair):
            continue
        for method in sorted(methods):
            repeat = by_pair[name, method]
            if repeat.keys() != seeds:
                raise ValueError("incomplete architecture, method and seed grid")
            rows = list(repeat.values())
            validation = {key: _median([r["metrics"][key] for r in rows]) for key in ERRORS}
            validation.update(
                elapsed_s=_median([r["elapsed_s"] for r in rows]),
                parameters=_median([r["parameters"] for r in rows]),
            )
            result.append(
                dict(
                    architecture=name,
                    method=method,
                    validation=validation,
                    test={key: _median([r["test_metrics"][key] for r in rows]) for key in ERRORS},
                    fronts=[],
                )
            )
    for label, keys in FRONTS.items():
        costs = np.array([[row["validation"][key] for key in keys] for row in result])
        for row, eligible in zip(result, frontier(costs), strict=True):
            if eligible:
                row["fronts"].append(label)
    return result


def fresh_profiles() -> list[tuple[np.ndarray, float, float]]:
    """Unseen mixed forcing and off-grid settings. Freeze this design before comparison."""
    from battery.ml.spme_design import forcing

    return [
        (current, (0.50, 0.60)[i % 2], (20.0, 30.0)[(i // 2) % 2])
        for i, current in enumerate(forcing(24, 9432026))
    ]


def verify_diagnostics(history: list[dict], spec: Trial) -> None:
    """Ensure every sampled objective and pair can be interpreted by the inspector."""
    weights = spec.weights()
    names = weights.keys()
    steps = sorted({*range(0, spec.steps, spec.record_every), spec.steps - 1})
    if (
        names != {"pde", "salt", "voltage", "flux", "voltage_slope"}
        or min(weights.values()) <= 0
        or [r["step"] for r in history] != steps
    ):
        raise ValueError("expected five objectives and a complete update history")
    for row in history:
        for key in ("losses", "weights", "norms"):
            if row[key].keys() != names or any(not isfinite(x) or x < 0 for x in row[key].values()):
                raise ValueError("invalid sampled objective")
        matrix = row["cosines"]
        if matrix.keys() != names or any(v.keys() != names for v in matrix.values()):
            raise ValueError("missing gradient pairs")
        for key in names:
            for other in names:
                value = matrix[key][other]
                if value != matrix[other][key] or (value is not None and not -1 <= value <= 1):
                    raise ValueError("invalid gradient cosine")


def control_summary(records: list[dict]) -> list[dict]:
    """Aggregate the four paired controls on the new 24-drive challenge."""
    from battery.ml.study_metrics import aggregate

    grouped = defaultdict(dict)
    for row in records:
        cfg = row["config"]
        label = cfg["mode"] if cfg["mode"] != "hybrid" else cfg["method"]
        seed = cfg["seed"]
        if len(row["drives"]) != 24 or seed in grouped[label]:
            raise ValueError("duplicate or incomplete control")
        grouped[label][seed] = aggregate(row["drives"])
    names = {
        "physics": "Physics only",
        "data": "Data only",
        "fixed": "Fixed hybrid",
        "annealing": "Annealed hybrid",
    }
    if grouped.keys() != names.keys() or any(s.keys() != {113, 127, 139} for s in grouped.values()):
        raise ValueError("expected all paired controls")
    return [
        {
            "label": label,
            **{k: _median([v[k] for v in grouped[arm].values()]) for k in (*ACCURACY, "peak_mv")},
        }
        for arm, label in names.items()
    ]
