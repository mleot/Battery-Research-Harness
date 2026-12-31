"""Local-only scoring, measured reference and self-contained experiment inspector."""

import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from battery.domain.protocol import ProtocolProgram
from battery.ml.hybrid_study import Trial, restore
from battery.ml.operator_zoo import ORIGINAL
from battery.ml.spme_dynamics import DT, TIMES
from battery.ml.study_metrics import Drive, aggregate, frontier, seed_summary
from battery.simulation.calibration import FULL, calibrated_program, withdrawn_ah
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator
from battery.simulation.spme_operator import cell
from battery.tools.cell import calibrated_example
from battery.tools.citations import balance_sources, citation_records, linked_html
from benchmarks.lab_fit import sources
from benchmarks.m50_data import DOI, HASHES, read_cell
from benchmarks.state_fit import digest


def measured_example(directory: Path) -> dict:
    """Replay the held-out 2.5 A discharge at original sample times over 0.5–4 Ah."""
    trace = read_cell(directory, "03")[12]
    options = calibrated_example().cell_calibration
    if options.curve.source_sha256 != HASHES["02"]:
        raise ValueError("expected an independent cell 02 calibration")
    t = np.asarray(trace.time_s)
    q = withdrawn_ah(trace.time_s, trace.current_a)
    keep = (q >= 0.5) & (q <= 4)
    times = np.arange(0, t[keep][-1] + DT, DT)
    program = ProtocolProgram(
        protocol_id="lg-m50",
        revision=1,
        time_s=times,
        current_a=np.interp(times, t, trace.current_a),
    )
    soc = options.curve.initial_soc(trace.rested_voltage_v)
    adjusted, shift, _ = calibrated_program(
        program, soc, trace.temperature_c, options, trace.rested_voltage_v
    )

    def solve(profile: ProtocolProgram, initial: float, offset: np.ndarray) -> list[float]:
        spec = SimulationSpec(experiment=profile, initial_soc=initial)
        result = Simulator(spec, temperature_k=trace.temperature_c + 273.15).solve()
        if len(result.voltage_v) != len(times) or not np.allclose(result.time_s, times):
            raise ValueError("truncated measured replay")
        return np.interp(t[keep], times, result.voltage_v + offset).tolist()

    return dict(
        citations=citation_records("m50-calibration"),
        name="LG M50 · cell 03 · 2.5 A discharge",
        source=f"https://doi.org/{DOI}",
        sha256=HASHES["03"],
        calibration_sha256=HASHES["02"],
        time_s=t[keep].tolist(),
        current_a=np.asarray(trace.current_a)[keep].tolist(),
        voltage_v=np.asarray(trace.voltage_v)[keep].tolist(),
        nominal_v=solve(program, FULL, np.zeros(len(times))),
        calibrated_v=solve(adjusted, soc, shift),
    )


def render(record: dict) -> str:
    template = Path(__file__).with_name("training_inspector.html").read_text()
    if template.count("__EXPERIMENT_JSON__") != 1:
        raise ValueError("invalid experiment template")
    payload = json.dumps(record, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return linked_html(template.replace("__EXPERIMENT_JSON__", payload), record)


def _profiles(data: Path) -> tuple[list[dict], list[tuple]]:
    profiles = []
    rows = []
    for split in ("validation", "test"):
        with np.load(data / f"{split}.npz", allow_pickle=False) as a:
            for i, (current, settings, v, c) in enumerate(
                zip(a["current"], a["settings"], a["voltage"], a["salt"], strict=True)
            ):
                soc, temp = settings
                family = (
                    "Validation"
                    if split == "validation"
                    else ("Pulse" if i < 12 else "Chirp" if i < 24 else "Constant")
                )
                profiles.append(
                    dict(
                        name=f"{family} {i + 1:02d}",
                        split=split,
                        soc=float(soc),
                        temperature_c=float(temp),
                        time_s=TIMES.tolist(),
                        current_a=current.tolist(),
                        voltage_v=v.tolist(),
                        salt_mol_m3=(1000 * c[:, 0]).tolist(),
                    )
                )
                rows.append((Drive.prepare(cell(soc, temp), current), v, c))
    return profiles, rows


# Only the original five state layouts are compatible with PR 29. This exception
# is for replay. Queue execution still requires the exact installed sources.
V1_SOURCES = {
    "balancing": "4e1f88ef1af4c9eb5d48d78006be5e5e8321874d7b840b8c1fecd41ebb610137",
    "operator_zoo": "1be07a31c405bbc20e1970b1b4a93adb245c77b0b6255d398bee26419d10a39a",
    "hybrid_study": "da7e5a8b7d024426277c6df5812920dc333bcbe5773bc6d8e1198ec038bbc970",
    "spme_training": "6e4cacf3d0ae87592834eeb3aa8f50390525a672b0b9760c3cc045caf263c441",
}


def compatible(plan: dict, installed: dict[str, str]) -> bool:
    if plan["sources"] == installed:
        return True
    return plan["sources"] == V1_SOURCES and all(
        t["architecture"] in ORIGINAL for t in plan["trials"]
    )


def load_runs(out: Path) -> tuple[dict, dict, list]:
    plan = json.loads((out / "schedule.json").read_text())
    bundle = out / "train.npz"
    if digest(bundle) != plan["bundle"]:
        raise ValueError("changed training bundle")
    with np.load(bundle, allow_pickle=False) as a:
        step = a["step"].astype(np.float32)
        if json.loads(str(a["design"])) != {k: v for k, v in plan.items() if k != "bundle"}:
            raise ValueError("changed trial settings")
    if not compatible(plan, sources(Path(__file__).resolve().parents[1] / "battery/ml")):
        raise ValueError("changed trainer source")
    weights = out / "weights.npz"
    if digest(weights) != (out / "weights.sha256").read_text().strip():
        raise ValueError("changed model archive")
    with np.load(weights, allow_pickle=False) as a:
        arrays = dict(a)
    meta = json.loads(str(arrays.pop("metadata")))
    if meta["bundle"] != plan["bundle"] or len(meta["results"]) != len(plan["trials"]):
        raise ValueError("model archive does not match schedule")
    models = []
    for i, params in enumerate(plan["trials"]):
        state = {k.split(".", 1)[1]: v for k, v in arrays.items() if k.startswith(f"{i}.")}
        if params["architecture"] == "coupled_ode" and not np.array_equal(
            state.get("operator.step"), step
        ):
            raise ValueError("changed physical diffusion step")
        models.append(restore(Trial(**params), state))
    return plan, meta, models


def summaries(runs: list[dict]) -> list[dict]:
    grouped = {}
    for r in runs:
        params = tuple((f.name, r[f.name]) for f in fields(Trial) if f.name != "seed")
        grouped.setdefault(params, []).append(r)
    return [
        dict(
            name=rows[0]["name"].rsplit(" · s", 1)[0] if len(rows) > 1 else rows[0]["name"],
            config=dict(key),
            seeds=[r["seed"] for r in rows],
            **seed_summary(rows),
        )
        for key, rows in grouped.items()
    ]


def evaluate(data: Path, out: Path, measured: Path | None = None) -> dict:
    plan, meta, models = load_runs(out)
    for k in ("train", "validation", "test"):
        if digest(data / f"{k}.npz") != plan["splits"][k]:
            raise ValueError(f"changed {k} split")
    profiles, rows = _profiles(data)
    count = sum(p["split"] == "validation" for p in profiles)
    runs = []
    for spec, info, model in zip(plan["trials"], meta["results"], models, strict=True):
        predictions = [drive.compare(model, v, c) for drive, v, c in rows]
        mode = spec["mode"]
        name = (
            spec["architecture"] + " · " + (spec["method"] if mode == "hybrid" else mode + " only")
        )
        if len({(s["labels"], s["width"], s["seed"]) for s in plan["trials"]}) > 1:
            name += f" · {0 if mode == 'physics' else spec['labels']} labels · w{spec['width']} · s{spec['seed']}"
        runs.append(
            dict(
                **spec,
                **info,
                citations=citation_records(
                    "chen2020", *balance_sources(spec["method"], Trial(**spec).weights())
                ),
                name=name,
                predictions=predictions,
                metrics=aggregate(predictions[:count]),
                test_metrics=aggregate(predictions[count:]),
            )
        )
    eligible = frontier(
        np.array([[r["metrics"][k] for k in ("voltage_rmse_mv", "salt_rmse_mol_m3")] for r in runs])
    )
    for run, flag in zip(runs, eligible, strict=True):
        run["pareto"] = flag
    setup = {k: max(r[k] for r in runs) for k in ("steps", "width", "labels", "virtual")}
    setup.update(
        device=meta["device"],
        torch=meta["torch"],
        train_sha256=plan["splits"]["train"],
        weights_sha256=digest(out / "weights.npz"),
        bundle_sha256=plan["bundle"],
        splits=plan["splits"],
        sources=plan["sources"],
    )
    record = dict(version=1, setup=setup, profiles=profiles, runs=runs, groups=summaries(runs))
    if measured is not None:
        record["measured"] = measured_example(measured)
    return record


def report(data: Path, out: Path, measured: Path | None = None) -> None:
    record = evaluate(data, out, measured)
    (out / "results.json").write_text(json.dumps(record, allow_nan=False) + "\n")
    (out / "index.html").write_text(render(record))
    for r in record["runs"]:
        print(r["name"], r["metrics"]["voltage_rmse_mv"], r["metrics"]["salt_rmse_mol_m3"])
    print(out / "index.html")
