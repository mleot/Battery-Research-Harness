"""Secondary linearized noise diagnostic, conditional on the same 24 trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.state_design import TEST, recipe, solvers
from battery.ml.state_metrics import noise_diagnostic
from battery.ml.state_response import bind_state
from benchmarks.state_data import STUDY, TEST_IDS
from benchmarks.state_evaluate import CONTROL, load_models
from benchmarks.state_fit import digest


def run(directory: Path) -> dict:
    models = load_models(directory)
    with np.load(directory / "test.npz", allow_pickle=False) as data:
        target = data["dfn_v"]
        q = data["q"]
    sd = CONTROL.fit.sensitivity.noise_sd_v
    seed = 31782
    rng = np.random.default_rng(seed)
    results = {}
    for family in TEST:
        indices = []
        voltages = {k: [] for k in models}
        jacobians = {k: [] for k in models}
        for i in (0, 1):
            low, _ = solvers(recipe(family, i))
            offset = TEST_IDS.index((family, i)) * STUDY.test_draws
            rows = list(range(offset, offset + STUDY.test_draws))
            indices.extend(rows)
            for arm, ensemble in models.items():
                response = bind_state(low, ensemble)
                for row in rows:
                    v, j = response(q[row])
                    voltages[arm].append(v)
                    jacobians[arm].append(j)
        truth = target[indices]
        diagnostic = noise_diagnostic(
            truth,
            {k: np.stack(v) for k, v in voltages.items()},
            {k: np.stack(v) for k, v in jacobians.items()},
            rng.normal(0, sd, (*truth.shape, 1000)),
            STUDY,
        )
        results[family] = diagnostic.model_dump()
    return dict(
        seed=seed,
        noise_sd_v=sd,
        weights=digest(directory / "weights.npz"),
        test=digest(directory / "test.npz"),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory), indent=2, allow_nan=False))
