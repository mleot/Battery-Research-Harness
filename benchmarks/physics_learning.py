"""Reproducible, independent synthetic inversion and measured aging experiments."""

import json
import platform
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import pybamm
import torch

from battery.data.adapters.eis_aging import CELLS, SHA256, SIZE, SOURCE, read_aging
from battery.ml.aging import AgingSpec, evaluate_forecast, prepare_fold, train_forecast
from battery.ml.anchored import Anchor, OperatorStudy, generate_training, train_operator
from battery.ml.datasets import Family
from battery.ml.pilot import Recovery, protocol
from battery.ml.recovery_metrics import forward_error, score
from battery.simulation.inference import fit_parameters
from battery.simulation.models import ModelSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import screen
from battery.simulation.solver import Simulator
from battery.tools.citations import citation_records


def fetch_archive(path: Path) -> None:
    if path.exists():
        return
    with urlopen(SOURCE, timeout=90) as stream, path.with_suffix(".part").open("wb") as target:
        while chunk := stream.read(1024 * 1024):
            if target.tell() + len(chunk) > SIZE:
                raise ValueError("EIS download exceeds pinned byte count")
            target.write(chunk)
        if target.tell() != SIZE:
            raise ValueError("incomplete EIS archive")
    path.with_suffix(".part").rename(path)


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def aging(path: Path, out: Path, spec: AgingSpec, device: str) -> dict:
    start = perf_counter()
    hz, x, y = read_aging(path)
    folds = {}
    for i, cell in enumerate(CELLS):
        fold = prepare_fold(x, y, i, spec)
        actual = fold.targets[i]
        predictions = {
            "Persistence": fold.persistence[i],
            "Mean curve": fold.targets[fold.train].mean(0),
        }
        predictions["Mean loss"] = fold.persistence[i] + (
            fold.targets[fold.train] - fold.persistence[fold.train]
        ).mean(0)
        for name in ("GRU", "Regularized", "Fade GRU"):
            model, predictions[name] = train_forecast(
                fold,
                spec,
                regularized=name == "Regularized",
                device=device,
                fade=name == "Fade GRU",
            )
            torch.save(model.cpu().state_dict(), out / f"{cell}-{name}.pt")
        np.savez_compressed(
            out / f"{cell}.npz",
            actual=actual,
            center=fold.center,
            scale=fold.scale,
            frequency_hz=hz,
            **predictions,
        )
        folds[cell] = {
            "training_cells": [CELLS[t] for t in fold.train],
            "forecasts": len(actual),
            "scores": {
                k: evaluate_forecast(actual, v, spec).model_dump() for k, v in predictions.items()
            },
        }
        print("Held out", cell, "·", len(actual), "forecasts", flush=True)
    result = {
        "settings": spec.model_dump(),
        "sha256": SHA256,
        "source": SOURCE,
        "folds": folds,
        "elapsed_s": perf_counter() - start,
    }
    result["citations"] = citation_records("impedance-aging")
    _write(out / "aging.json", result)
    return result


def inversion(out: Path, spec: OperatorStudy, device: str) -> dict:
    start = perf_counter()
    data = generate_training(spec)
    np.savez_compressed(out / "training.npz", **vars(data))
    costs = {"training_data_s": perf_counter() - start}
    models = {}
    for name in ("Voltage", "Jacobian"):
        before = perf_counter()
        model = train_operator(data, spec, derivatives=name == "Jacobian", device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        costs[name + "_training_s"] = perf_counter() - before
        models[name] = model.cpu()
        torch.save(model.state_dict(), out / f"{name}.pt")
        print(name, "trained", flush=True)
    profiles = {}
    families: tuple[Family, ...] = ("pulse", "wave")
    for idx, family in enumerate(families):
        rng = np.random.default_rng(spec.seed + 1 + idx)
        recipe = protocol(family, spec.test_factor)
        before = perf_counter()
        sim = Simulator(recipe, COORDINATES)
        anchor = Anchor.from_solver(sim)
        costs[family + "_anchor_s"] = perf_counter() - before
        dfn = Simulator(recipe.model_copy(update={"model": ModelSpec(family="DFN")}), COORDINATES)
        methods = {
            "Linear": anchor.linear,
            **{k: m.bind(anchor) for k, m in models.items()},
            "Direct SPMe": sim.response,
        }
        observations = {"SPMe": [], "DFN": []}
        forward = []
        trajectories = {}
        sigma = spec.fit.sensitivity.noise_sd_v
        for row, q in enumerate(
            rng.uniform(-spec.fit.log_bound, spec.fit.log_bound, (spec.test_draws, 4))
        ):
            v, j = sim.response(q)
            forward.append(
                {
                    k: forward_error(fn, q, v, j).model_dump()
                    for k, fn in methods.items()
                    if k != "Direct SPMe"
                }
            )
            noise = rng.normal(0, sigma, len(v))
            for source, clean in (("SPMe", v), ("DFN", dfn.solve(q).voltage_v)):
                target = clean + noise
                trajectories[f"{source}_{row}"] = target
                fits = {
                    k: fit_parameters(fn, target, sim.reference, spec.fit)
                    for k, fn in methods.items()
                }
                observations[source].append(Recovery(row=row, truth=q, noise_sd_v=sigma, fits=fits))
            print(family, row + 1, "of", spec.test_draws, flush=True)
        np.savez_compressed(out / f"{family}.npz", **vars(anchor), **trajectories)
        profiles[family] = {
            "recipe": recipe.model_dump(),
            "reference": [p.model_dump() for p in sim.reference],
            "nominal_screen": screen(anchor.jacobian_v, spec.fit.sensitivity).model_dump(),
            "forward": forward,
            "scores": {k: score(v).model_dump() for k, v in observations.items()},
            "observations": {k: [r.model_dump() for r in rows] for k, rows in observations.items()},
        }
    costs["total_s"] = perf_counter() - start
    result = {
        "settings": spec.model_dump(),
        "coordinates": COORDINATES,
        "timing": costs,
        "profiles": profiles,
    }
    result["citations"] = citation_records("inversion")
    _write(out / "inversion.json", result)
    return result


def manifest(out: Path, revision: str, device: str) -> dict:
    hashes = {}
    for path in sorted(out.iterdir()):
        if path.name != "manifest.json":
            with path.open("rb") as stream:
                hashes[path.name] = file_digest(stream, "sha256").hexdigest()
    result = {
        "revision": revision,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "pybamm": pybamm.__version__,
        "numpy": np.__version__,
        "device": device,
        "accelerator": torch.cuda.get_device_name() if device == "cuda" else None,
        "sha256": hashes,
    }
    _write(out / "manifest.json", result)
    return result
