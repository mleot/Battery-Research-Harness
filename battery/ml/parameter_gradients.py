"""Compare sampled loss gradients and evaluate on held-out amplitude profiles."""

import numpy as np

from battery.ml.anchored import Anchor, OperatorStudy, ResidualOperator, TrainingSet
from battery.ml.pilot import protocol
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator


def summarize(history: list[dict]) -> dict:
    """Summarize sampled gradients with a defined direction and positive applied weights."""
    if not history:
        raise ValueError("nonempty history required")
    out = {}
    for key in history[0]["weights"]:
        if key == "voltage":
            continue
        rows = [
            r
            for r in history
            if r["weights"][key] > 0
            and r["weights"]["voltage"] > 0
            and r["cosines"]["voltage"][key] is not None
        ]
        cosines = [r["cosines"]["voltage"][key] for r in rows]
        ratios = [
            (r["norms"][key] * r["weights"][key])
            / (r["norms"]["voltage"] * r["weights"]["voltage"])
            for r in rows
        ]
        out[key] = dict(
            active=len(rows),
            opposed=sum(c < 0 for c in cosines),
            median_cosine=float(np.median(cosines)) if rows else None,
            median_weighted_norm_ratio=float(np.median(ratios)) if rows else None,
        )
    return out


def score(models: dict[str, ResidualOperator], spec: OperatorStudy, data: TrainingSet) -> dict:
    scores = {}
    for i, family in enumerate(("pulse", "wave")):
        sim = Simulator(protocol(family, spec.test_factor), COORDINATES)
        anchor = Anchor.from_solver(sim)
        rng = np.random.default_rng(spec.seed + 1 + i)
        q = rng.uniform(-spec.fit.log_bound, spec.fit.log_bound, (spec.test_draws, 4))
        if (anchor.current_a == data.currents_a).all(axis=1).any() or (q[:, None, :] == data.q).all(
            axis=-1
        ).any():
            raise ValueError("held-out drive or parameter vector found in training data")
        v, j = (np.stack(t) for t in zip(*(sim.response(row) for row in q), strict=True))
        scores[family] = {}
        for name, model in models.items():
            response = model.bind(anchor)
            voltage, jacobian = (
                np.stack(t) for t in zip(*(response(row) for row in q), strict=True)
            )
            by_coordinate = np.linalg.norm(jacobian - j, axis=(0, 1)) / np.linalg.norm(
                j, axis=(0, 1)
            )
            scores[family][name] = dict(
                voltage_rmse_mv=float(1000 * np.sqrt(np.mean((voltage - v) ** 2))),
                jacobian_relative_error=float(np.linalg.norm(jacobian - j) / np.linalg.norm(j)),
                column_relative_error=dict(zip(COORDINATES, by_coordinate.tolist(), strict=True)),
            )
    return scores
