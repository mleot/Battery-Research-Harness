"""Re-solve all 32 evaluation profiles using only the frozen 100k control and PyBaMM."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.particle import application_currents, random_currents, reference_field
from benchmarks.particle_report import render, score_profiles
from benchmarks.state_fit import digest

FROZEN = Path(__file__).resolve().parents[1] / "docs/evidence/long-control"
CONTROL = dict(
    method="fixed",
    steps=100000,
    labels=10000,
    points=5000,
    width=200,
    time_std=10.0,
    seed=41,
    record_every=1000,
    pde_weight=0.1,
    boundary_weight=1.0,
    data_weight=0,
    inventory_weight=0,
)


def _verify_objectives(trial: dict) -> None:
    weights = {"pde": 0.1, "boundary": 1.0}
    history = trial["history"]
    recorded = [*range(0, CONTROL["steps"], CONTROL["record_every"]), CONTROL["steps"] - 1]
    if trial["active_weights"] != weights or [row["step"] for row in history] != recorded:
        raise ValueError("unexpected physics objectives or update history")
    for row in history:
        if (
            any(row[k].keys() != weights.keys() for k in ("losses", "weights", "norms", "cosines"))
            or any(col.keys() != weights.keys() for col in row["cosines"].values())
            or any(not np.isclose(row["weights"][k], v, rtol=1e-7) for k, v in weights.items())
        ):
            raise ValueError("unexpected physics objectives in training history")


def replay(root: Path = FROZEN) -> dict:
    """Regenerate synthetic test labels locally. No training data or accelerator required."""
    report = json.loads((root / "report.json").read_text())
    job = report["job"]
    spec = job["spec"]
    if (
        report["version"] != "1.0"
        or len(report["trials"]) != 1
        or report["trials"][0]["spec"] != spec
        or report["length"] != job["length"]
        or job["length"] != 1.0
        or job["arm"] != "physics"
        or job["probe"]
        or spec != CONTROL
        or report["design"]["labels_per_scale"] != 10000
        or report["design"]["virtual_per_scale"] != 10000
        or report["design"]["pybamm"] != "26.12.0.0"
        or report["progress"]["completed_steps"] != 100000
        or report["progress"]["remaining_steps"]
    ):
        raise ValueError("expected the completed smooth physics-only control")
    _verify_objectives(report["trials"][0])
    if digest(root / "operator-000.npz") != report["trials"][0]["sha256"]:
        raise ValueError("changed frozen operator")
    groups = application_currents()
    groups["id0"] = random_currents(1.0, 16, 300)
    profiles = []
    for group, currents in groups.items():
        for number, current in enumerate(currents, 1):
            target = reference_field(current)[-1]
            profiles.append(dict(group=group, number=number, current=current, reference=target))
    initial = float(profiles[0]["reference"][0])
    if any(abs(row["reference"][0] - initial) > 1e-7 for row in profiles):
        raise ValueError("inconsistent rested particle start")
    with np.load(root / "operator-000.npz", allow_pickle=False) as weights:
        start = float(weights["initial"])
    if abs(start - initial) > 1e-7:
        raise ValueError("changed frozen particle start")
    return score_profiles(root, report, profiles, start, tuple(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    html = render(replay())
    with args.output.open("x", encoding="utf-8") as file:
        file.write(html)
