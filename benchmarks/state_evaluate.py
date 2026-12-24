"""Evaluate frozen weights, with separate DFN-calibrated and raw SPMe controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from battery.ml.discrepancy import calibrate, fit_correction
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.ml.pilot import Recovery
from battery.ml.state_design import recipe, solvers
from battery.ml.state_network import EPOCHS, SEEDS, StateResidual
from battery.ml.state_response import bind_state
from battery.simulation.inference import fit_parameters
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import screen
from battery.simulation.solver import Simulator
from benchmarks.state_data import STUDY, TEST_IDS, TRAIN_IDS
from benchmarks.state_fit import digest
from benchmarks.state_train import NETWORK

CONTROL = DiscrepancySpec()


def load_models(directory: Path) -> dict[str, tuple[StateResidual, ...]]:
    design = json.loads((directory / "design.json").read_text())
    if (
        design["settings"] != STUDY.model_dump()
        or design["recipes"] != [recipe(*p).model_dump(mode="json") for p in TRAIN_IDS + TEST_IDS]
        or any(design[k] != digest(directory / f"{k}.npz") for k in ("train", "test"))
    ):
        raise ValueError("study split or design changed")
    models = {}
    with np.load(directory / "weights.npz", allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if (
            meta["train"] != design["train"]
            or meta["network"] != digest(NETWORK)
            or meta["epochs"] != EPOCHS
            or tuple(meta["seeds"]) != SEEDS
        ):
            raise ValueError("unexpected training or network")
        for arm in ("masked", "state"):
            group = []
            for seed in SEEDS:
                model = StateResidual(arm == "state")
                model.load_state_dict(
                    {k: torch.from_numpy(data[f"{arm}.{seed}.{k}"]) for k in model.state_dict()}
                )
                group.append(model.eval().double())
            models[arm] = tuple(group)
    return models


def evaluate(directory: Path, family: str, index: int) -> None:
    torch.set_num_threads(1)
    spec = recipe(family, index)
    low, high = solvers(spec)
    base = Simulator(spec, COORDINATES)
    control = fit_correction(calibrate(base, high, CONTROL), CONTROL, "tangent")
    models = load_models(directory)
    methods = {
        "raw": base.response,
        "tangent": control.bind(base),
        **{k: bind_state(low, m) for k, m in models.items()},
    }
    records = []
    with np.load(directory / "test.npz", allow_pickle=False) as test:
        for i, q in enumerate(STUDY.parameters(family, index)):
            row = TEST_IDS.index((family, index)) * STUDY.test_draws + i
            if not np.array_equal(test["q"][row], q):
                raise ValueError("unexpected evaluation draw")
            target = test["dfn_v"][row]
            rng = np.random.default_rng([STUDY.seed, 3, row])
            sd = CONTROL.fit.sensitivity.noise_sd_v
            obs = target + rng.normal(0, sd, target.shape)
            # Sensitivities at synthetic truth are for screening and diagnostics only.
            _, j = high.response(q)
            predictions = {k: fn(q) for k, fn in methods.items()}
            minima = [
                screen(m, CONTROL.fit.sensitivity).singular_values[-1]
                for m in (j, predictions["raw"][1])
            ]
            fits = {
                k: fit_parameters(fn, obs, low.reference, CONTROL.fit) for k, fn in methods.items()
            }
            recovery = Recovery(row=row, noise_sd_v=sd, truth=q, fits=fits)
            records.append(
                dict(
                    recovery=recovery.model_dump(),
                    minima=minima,
                    observation_v=obs.tolist(),
                    predicted_v={k: v.tolist() for k, (v, _) in predictions.items()},
                )
            )
            print(family, index, i + 1, flush=True)
    with (directory / f"{family}-{index}.json").open("x") as out:
        json.dump(
            dict(
                weights=digest(directory / "weights.npz"),
                test=digest(directory / "test.npz"),
                rows=records,
            ),
            out,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, args.directory, *pair) for pair in TEST_IDS]
        for job in jobs:
            job.result()
