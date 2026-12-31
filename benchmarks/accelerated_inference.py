"""Synthetic CPU transfer study. Run with python -m benchmarks.accelerated_inference OUTPUT."""

import argparse
import json
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pybamm
import torch

from battery.ml.aging_posterior import VoltageGrid
from battery.simulation.cycle_skipping import AgingTrace, CycleSolver, Cycling
from battery.tools.citations import citation_records

NOISE_V = 0.001
SEED = 1231
GRID = np.linspace(np.log(1e-20), np.log(3e-19), 17)
PEAKS = (2, 4)


def simulate(solver: CycleSolver, peak: int, log_d: float, stride: int = 1) -> AgingTrace:
    # Roundoff of exp(log(bound)) must not trip endpoint validation.
    if not GRID[0] <= log_d <= GRID[-1]:
        raise ValueError("Outside the pilot prior")
    return solver.run(
        Cycling(
            peak_a=peak, diffusivity_m2_s=float(np.exp(log_d).clip(1e-20, 3e-19)), stride=stride
        )
    )


def compare(solver: CycleSolver, peak: int) -> tuple[VoltageGrid, VoltageGrid, dict]:
    full, fast, records = [], [], []
    for i, node in enumerate(GRID):
        runs = {}
        times = {}
        for stride in (1, 6) if i % 2 else (6, 1):
            start = perf_counter()
            runs[stride] = simulate(solver, peak, node, stride)
            times[stride] = perf_counter() - start
        ref, candidate = runs[1], runs[6]
        indices = np.array(candidate.anchors) - 1
        full.append(ref.voltage_v[-1])
        fast.append(candidate.voltage_v[-1])
        records.append(
            dict(
                log_d=node,
                full_s=times[1],
                fast_s=times[6],
                cycles=candidate.anchors,
                fallbacks=candidate.fallbacks,
                inventory_error_mol=candidate.inventory_error_mol,
                reference_loss_mol=ref.loss_mol.tolist(),
                anchor_loss_mol=candidate.loss_mol.tolist(),
                max_loss_error_mol=np.max(abs(ref.loss_mol[indices] - candidate.loss_mol)),
                max_voltage_error_v=np.max(abs(ref.voltage_v[indices] - candidate.voltage_v)),
            )
        )
    # Estimate the time-dependent bias at three predeclared nodes. Audit on the rest.
    diff = np.array(full) - fast
    bias = diff[::8].mean(axis=0)
    audit = np.delete(diff, [0, 8, 16], axis=0)
    error = np.max(abs(audit - bias))
    fallback = bool(error > 0.1 * NOISE_V)
    return (
        VoltageGrid(GRID, np.array(full), NOISE_V),
        VoltageGrid(GRID, np.array(full) if fallback else fast + bias, NOISE_V),
        dict(
            peak_a=peak,
            runs=records,
            bias_v=bias.tolist(),
            raw_max_audit_v=np.max(abs(audit)),
            corrected_max_audit_v=error,
            full_training_fallback=fallback,
        ),
    )


def transfer(solver: CycleSolver, source: int, target: int, draws: np.ndarray) -> dict:
    reference, training, diagnostics = compare(solver, source)
    rng = np.random.default_rng(SEED + source)
    start = perf_counter()
    neural = training.train(SEED)
    training_s = perf_counter() - start
    rows = []
    for draw in draws:
        truth = simulate(solver, source, draw).voltage_v[-1]
        observed = truth + rng.normal(0, NOISE_V, size=truth.shape)
        held_out = simulate(solver, target, draw).voltage_v[-1]
        reference_error = np.max(abs(reference.interpolate(draw) - truth))
        accelerated_error = np.max(abs(training.interpolate(draw) - truth))
        record = dict(
            reference_error_v=reference_error,
            accelerated_error_v=accelerated_error,
            log_d=draw,
            observed_v=observed.tolist(),
            target_v=held_out.tolist(),
            fits={},
        )
        for name, method in (
            ("direct", reference.least_squares),
            ("bayes", reference.bayesian),
            ("neural", neural.predict),
        ):
            start = perf_counter()
            result = method(observed)
            estimate = result if name == "direct" else result.quantile(0.5)
            elapsed = perf_counter() - start
            start = perf_counter()
            prediction = simulate(solver, target, estimate).voltage_v[-1]
            fit = dict(
                log_d=estimate,
                abs_log_error=abs(estimate - draw),
                inference_s=elapsed,
                replay_s=perf_counter() - start,
                predicted_v=prediction.tolist(),
                rmse_mv=1000 * np.sqrt(np.mean((prediction - held_out) ** 2)),
            )
            if name != "direct":
                lo, hi = result.quantile(0.05), result.quantile(0.95)
                fit.update(interval90=[lo, hi], covered=bool(lo <= draw <= hi))
            record["fits"][name] = fit
        rows.append(record)
    summary = {}
    for name in ("direct", "bayes", "neural"):
        fits = [r["fits"][name] for r in rows]
        summary[name] = {
            k: np.median([f[k] for f in fits])
            for k in ("abs_log_error", "inference_s", "rmse_mv", "replay_s")
        }
        summary[name]["covered_count"] = (
            None if name == "direct" else sum(f["covered"] for f in fits)
        )
    return dict(
        source_a=source,
        target_a=target,
        training_s=training_s,
        solver=diagnostics,
        rows=rows,
        medians=summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    draws = np.random.default_rng(SEED).uniform(GRID[0], GRID[-1], 16)
    start = perf_counter()
    solver = CycleSolver()
    build_s = perf_counter() - start
    simulate(solver, 2, GRID[8])
    # Fail closed. Any failed solve or fit aborts the entire run before publication.
    transfers = [transfer(solver, p, q, draws) for p, q in (PEAKS, PEAKS[::-1])]
    report = dict(
        seed=SEED,
        noise_v=NOISE_V,
        grid=GRID.tolist(),
        build_s=build_s,
        python=platform.python_version(),
        machine=platform.machine(),
        pybamm=pybamm.__version__,
        torch=torch.__version__,
        numpy=np.__version__,
        transfers=transfers,
        citations=citation_records("cycle-skipping", "aging-posterior"),
        source_sha256={
            str(path): sha256(path.read_bytes()).hexdigest()
            for path in (
                Path("battery/simulation/cycle_skipping.py"),
                Path("battery/ml/aging_posterior.py"),
                Path("benchmarks/accelerated_inference.py"),
            )
        },
        passed_synthetic_gate=all(
            t["medians"]["neural"]["abs_log_error"] <= 0.9 * t["medians"]["direct"]["abs_log_error"]
            for t in transfers
        ),
        failed_fits=0,
        failed_solves=0,
        total_s=perf_counter() - start,
    )
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for t in transfers:
        print(t["medians"])


if __name__ == "__main__":
    main()
