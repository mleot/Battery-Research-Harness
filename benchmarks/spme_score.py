"""Score raw nonlinear SPMe predictions, freeze full-budget ensembles and validation gates."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.adaptive import calibrate
from battery.ml.spme_dynamics import SaltNetwork, rollout
from battery.simulation.spme_operator import cell
from battery.tools.citations import citation_records
from benchmarks.state_fit import digest


def errors(
    data: dict[str, np.ndarray], members: tuple[SaltNetwork, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    volts = []
    salt = []
    for current, (soc, temp) in zip(data["current"], data["settings"], strict=True):
        _, c, v = rollout(cell(soc, temp), current, members)
        volts.append(v)
        salt.append(c.mean(0))
    dv = 1000 * (np.stack(volts) - data["voltage"][:, None])
    dc = 1000 * (np.stack(salt) - data["salt"])
    return (
        np.sqrt(np.mean(dv.mean(1) ** 2, axis=1)),
        np.sqrt(np.mean(dc**2, axis=(1, 2))),
        np.sqrt(np.mean(dv.var(1), axis=1)),
        np.sqrt(np.mean(dv**2, axis=(0, 2))),
    )


def evaluate(root: Path) -> dict:
    design = json.loads((root / "design.json").read_text())
    for name in ("train", "validation", "test"):
        if digest(root / f"{name}.npz") != design[name]:
            raise ValueError("unexpected experiment archive")
    with np.load(root / "spme.npz", allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        source = Path(__file__).resolve().parents[1] / "battery/ml/spme_training.py"
        if meta["source"] != digest(source) or meta["train"] != design["train"]:
            raise ValueError("unexpected training code or labels")
        arms = meta["arms"]
        operators = {"linear": ()}
        output = {}
        for j, (mode, count) in enumerate(arms):
            name = mode + str(count)
            members = tuple(
                SaltNetwork(w, u)
                for w, u in zip(
                    archive["branch"][j :: len(arms)], archive["trunk"][j :: len(arms)], strict=True
                )
            )
            if len(members) != 3:
                raise ValueError("incomplete seed group")
            operators[name] = members
            if count in (0, 64):
                for key in ("branch", "trunk"):
                    output[f"spme_{mode}.{key}"] = np.stack([getattr(m, key) for m in members])
    with np.load(root / "validation.npz", allow_pickle=False) as archive:
        validation = dict(archive)
    gates = {}
    released = {"physics0": "spme_physics", "data64": "spme_data", "hybrid64": "spme_hybrid"}
    for name in released:
        v, _, spread, _ = errors(validation, operators[name])
        gates[released[name]] = calibrate(spread, v).model_dump()
    output["calibration"] = np.array(json.dumps(gates))
    np.savez_compressed(root / "transport.npz", **output)
    with np.load(root / "test.npz", allow_pickle=False) as archive:
        test = dict(archive)
    results = {}
    for name, members in operators.items():
        v, c, spread, seeds = errors(test, members)
        groups = {
            "all": slice(None),
            "pulse": slice(0, 12),
            "chirp": slice(12, 24),
            "constant": slice(24, 32),
        }
        metrics = {
            g: dict(
                voltage_rmse_mv=np.sqrt(np.mean(v[idx] ** 2)),
                salt_rmse_mol_m3=np.sqrt(np.mean(c[idx] ** 2)),
            )
            for g, idx in groups.items()
        }
        if name in released:
            limit = gates[released[name]]["spread_limit_mv"]
            accepted = spread <= limit
            metrics["within_spread_limit"] = int(accepted.sum())
            metrics["accepted_voltage_rmse_mv"] = (
                np.sqrt(np.mean(v[accepted] ** 2)) if accepted.any() else None
            )
            indicator = spread + gates[released[name]]["offset_mv"]
            metrics["accepted_exceeding_indicator"] = int((accepted & (v > indicator)).sum())
            metrics["accepted_peak_profile_rmse_mv"] = (
                float(v[accepted].max()) if accepted.any() else None
            )
        results[name] = dict(**metrics, voltage_by_seed_mv=seeds.tolist())
    wins = {}
    for n in meta["spec"]["counts"]:
        wins[str(n)] = all(
            results[f"hybrid{n}"]["all"][key]
            < min(results["physics0"]["all"][key], results[f"data{n}"]["all"][key])
            for key in ("voltage_rmse_mv", "salt_rmse_mol_m3")
        )
    return dict(
        citations=citation_records("chen2020"),
        design=design,
        training=meta,
        gates=gates,
        export=digest(root / "transport.npz"),
        test_profiles=len(test["current"]),
        results=results,
        hybrid_wins=wins,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = evaluate(args.root)
    (args.root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, row in report["results"].items():
        print(name, row["all"], row.get("within_spread_limit"))
