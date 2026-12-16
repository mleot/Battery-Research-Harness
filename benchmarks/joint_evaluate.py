"""Score the four frozen objectives with identical observations and inverse settings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from battery.ml.discrepancy import calibrate, fit_correction
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.ml.joint_design import TEST_IDS, joint_recipe
from battery.ml.joint_network import ARMS, JointResidual
from battery.ml.pilot import Recovery
from battery.ml.state_design import solvers
from battery.ml.state_network import EPOCHS, SEEDS
from battery.ml.state_response import bind_state
from battery.simulation.inference import fit_parameters
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator
from benchmarks.joint_data import SPEC, design
from benchmarks.joint_train import SOURCE
from benchmarks.state_fit import digest


def load_models(directory: Path) -> dict[str, tuple[JointResidual, ...]]:
    meta = json.loads((directory / "design.json").read_text())
    if meta["design"] != design() or any(
        digest(directory / f"{k}.npz") != meta[k] for k in ("train", "test")
    ):
        raise ValueError("mismatched data or design")
    models = {}
    with np.load(directory / "weights.npz", allow_pickle=False) as data:
        training = json.loads(str(data["metadata"]))
        if (
            training["train"] != meta["train"]
            or training["epochs"] != EPOCHS
            or tuple(training["seeds"]) != SEEDS
            or training["sources"]
            != {k: digest(SOURCE / k) for k in ("state_network.py", "joint_network.py")}
        ):
            raise ValueError("unexpected training run")
        for arm in ARMS:
            group = []
            for seed in SEEDS:
                model = JointResidual(arm)
                model.load_state_dict(
                    {k: torch.from_numpy(data[f"{arm}.{seed}.{k}"]) for k in model.state_dict()}
                )
                group.append(model.double().eval())
            models[arm] = tuple(group)
    return models


def evaluate(directory: Path, pair: tuple[str, int], indices: tuple[int, ...]) -> None:
    torch.set_num_threads(1)
    spec = joint_recipe(pair)
    low, high = solvers(spec)
    base = Simulator(spec, COORDINATES)
    control = DiscrepancySpec(fit=SPEC.fit)
    tangent = fit_correction(calibrate(base, high, control), control, "tangent")
    methods = {k: bind_state(low, group) for k, group in load_models(directory).items()}
    methods["tangent"] = tangent.bind(base)
    with np.load(directory / "test.npz", allow_pickle=False) as test:
        for i in indices:
            row = TEST_IDS.index(pair) * SPEC.test_draws + i
            q = SPEC.parameters(pair)[i]
            if not np.array_equal(q, test["q"][row]):
                raise ValueError("unexpected test row")
            obs = SPEC.observation(row, test["target_v"][row])
            predictions = {name: fn(q) for name, fn in methods.items()}
            fits = {
                k: fit_parameters(fn, obs, low.reference, SPEC.fit) for k, fn in methods.items()
            }
            result = Recovery(
                row=row, noise_sd_v=SPEC.fit.sensitivity.noise_sd_v, truth=q, fits=fits
            )
            record = dict(
                recovery=result.model_dump(),
                weights=digest(directory / "weights.npz"),
                test=digest(directory / "test.npz"),
                obs_v=obs.tolist(),
                predicted_v={k: v.tolist() for k, (v, _) in predictions.items()},
                jacobian_v={k: j.tolist() for k, (_, j) in predictions.items()},
            )
            with (directory / f"row-{row:02d}.json").open("x") as file:
                json.dump(record, file, allow_nan=False)
            print(pair, i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    groups = 2 if args.workers > 4 else 1
    if any(args.directory.glob("row-*.json")):
        raise FileExistsError("use a fresh evaluation directory")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(evaluate, args.directory, p, tuple(range(i, SPEC.test_draws, groups)))
            for i in range(groups)
            for p in TEST_IDS
        ]
        for job in jobs:
            job.result()
