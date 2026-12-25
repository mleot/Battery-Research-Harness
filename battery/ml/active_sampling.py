"""Single-round prospective SPMe acquisition using only inputs and committee predictions."""

from dataclasses import dataclass

import numpy as np
from torch import nn

from battery.ml.hybrid_study import Trial, fit
from battery.ml.spme_design import conditions, forcing, inputs, reference
from battery.ml.spme_dynamics import TIMES
from battery.ml.study_metrics import Drive
from battery.simulation.spme_operator import cell

Committee = tuple[nn.Module, ...]
Labels = dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
METRICS = ("voltage_rmse_mv", "salt_rmse_mol_m3")


@dataclass(frozen=True)
class Pool:
    """Unlabeled inputs only. A profile is identified by its row within this draw."""

    current_a: np.ndarray
    settings: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.current_a.ndim != 2
            or self.current_a.shape[1] != len(TIMES)
            or not len(self.current_a)
            or self.settings.shape != (len(self.current_a), 2)
            or not np.isfinite(self.current_a).all()
            or not np.isfinite(self.settings).all()
            or np.max(abs(self.current_a)) > 4.5 + 1e-12
            or np.any(self.settings < (0.4, 15))
            or np.any(self.settings > (0.7, 35))
        ):
            raise ValueError("expected aligned, finite SPMe drives inside the training envelope")

    @classmethod
    def draw(cls, size: int, seed: int) -> "Pool":
        return cls(forcing(size, seed), conditions(size, seed + 1))

    def drive(self, index: int) -> Drive:
        return Drive.prepare(cell(*self.settings[index]), self.current_a[index])

    def features(self) -> np.ndarray:
        """Euclidean distance combines RMS current and differences in starting conditions."""
        return np.column_stack(
            (
                self.current_a / (4.5 * np.sqrt(len(TIMES))),
                self.settings / (0.30, 20.0),
            )
        )


def acquire(pool: Pool, spread_mv: np.ndarray, budget: int, diversity: float = 0.5) -> list[int]:
    """Given scores for the unlabeled suffix, return global row IDs without replacement.

    At each step use distance to the nearest initial or already selected row.
    Scale disagreement by its original maximum, distance by the remaining maximum.
    A zero signal contributes zero. Ties prefer the lowest row ID.
    """
    n = len(pool.current_a)
    if (
        spread_mv.ndim != 1
        or type(budget) is not int
        or not 1 <= budget <= len(spread_mv) < n
        or not np.isfinite(spread_mv).all()
        or np.any(spread_mv < 0)
        or not 0 <= diversity <= 1
    ):
        raise ValueError("expected a labeled prefix, valid budget and finite nonnegative scores")
    features = pool.features()
    initial = n - len(spread_mv)
    available = features[initial:]
    nearest = np.min(
        [np.linalg.norm(available - row, axis=1) for row in features[:initial]], axis=0
    )
    disagreement = spread_mv / (spread_mv.max() or 1)
    chosen = []
    for _ in range(budget):
        score = (1 - diversity) * disagreement + diversity * nearest / (nearest.max() or 1)
        score[chosen] = -np.inf
        index = int(np.argmax(score))
        chosen.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(available - available[index], axis=1))
    return [initial + i for i in chosen]


def disagreement(pool: Pool, initial: int, committee: Committee) -> np.ndarray:
    """RMS population disagreement in terminal voltage over 121 samples per candidate."""
    if len(committee) < 2 or not 0 < initial < len(pool.current_a):
        raise ValueError("expected a committee, labeled prefix and unlabeled suffix")
    scores = []
    for i in range(initial, len(pool.current_a)):
        drive = pool.drive(i)
        volts = np.stack([drive.predict(member)[0] for member in committee])
        scores.append(1000 * np.sqrt(volts.var(axis=0).mean()))
    return np.array(scores)


def label(pool: Pool, indices: list[int]) -> Labels:
    """Call PyBaMM exactly once per requested unique profile. Never replace failed solves."""
    if (
        not indices
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < len(pool.current_a) for i in indices)
    ):
        raise ValueError("expected unique profile IDs from this pool")
    return {i: reference((pool.current_a[i], *pool.settings[i])) for i in indices}


def train_committee(pool: Pool, labels: Labels, seeds: tuple[int, ...], steps: int) -> Committee:
    """Refit each member from scratch with the same supervised DeepONet objective."""
    if len(set(seeds)) != len(seeds) or len(seeds) < 2 or not labels:
        raise ValueError("expected distinct member seeds and a nonempty labeled set")
    arrays = inputs(pool.current_a[list(labels)])
    arrays["mass"] = cell(0.55, 25.0).mass
    for key, values in zip(
        ("salt", "voltage", "gradient", "base"), zip(*labels.values(), strict=True), strict=True
    ):
        arrays[key] = np.stack(values)
    members = []
    for seed in seeds:
        spec = Trial(mode="data", seed=seed, labels=len(labels), steps=steps)
        member, log = fit(arrays, spec, "cpu")
        if log["labels_seen"] != len(labels):
            raise RuntimeError("increase the number of updates to sample every acquired label")
        members.append(member)
    return tuple(members)


def evaluate(pool: Pool, labels: Labels, committee: Committee) -> dict:
    """Raw ensemble means compared with every held-out trajectory, with no substitution."""
    if not committee or set(labels) != set(range(len(pool.current_a))):
        raise ValueError("expected complete test labels and a trained committee")
    errors = np.empty((len(labels), 2))
    failures = []
    for i, (salt, voltage, _, _) in labels.items():
        if (
            salt.shape != (len(TIMES), 60)
            or voltage.shape != TIMES.shape
            or not (np.isfinite(salt).all() and np.isfinite(voltage).all())
        ):
            raise ValueError("expected full reference voltage and electrolyte traces")
        try:
            drive = pool.drive(i)
            estimates = [drive.predict(member) for member in committee]
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            failures.append(dict(index=i, reason=str(exc)))
            continue
        predicted_v, predicted_salt = (
            np.mean(group, axis=0) for group in zip(*estimates, strict=True)
        )
        errors[i] = (
            1000 * np.sqrt(np.mean((predicted_v - voltage) ** 2)),
            1000 * np.sqrt(np.mean((predicted_salt - salt) ** 2)),
        )
    # Avoid reporting apparently good averages after dropping failed predictions.
    values = None if failures else np.sqrt(np.mean(np.square(errors), axis=0)).tolist()
    return dict(
        failures=failures,
        metrics=dict(zip(METRICS, values, strict=True)) if values else None,
        by_profile=None if failures else {k: errors[:, j].tolist() for j, k in enumerate(METRICS)},
    )


def compare(results: list[dict]) -> dict:
    """Pool equally sized holdouts across pairs. Any failure blocks a win."""
    if not results:
        raise ValueError("expected paired evaluations")
    means = {}
    for arm in ("active", "random"):
        metrics = [pair[arm]["metrics"] for pair in results]
        if any(
            row is None or pair[arm]["failures"] for pair, row in zip(results, metrics, strict=True)
        ):
            return dict(pooled=None, active_wins=False)
        means[arm] = {k: float(np.sqrt(np.mean([row[k] ** 2 for row in metrics]))) for k in METRICS}
    return dict(
        pooled=means,
        active_wins=all(means["active"][k] < means["random"][k] for k in METRICS),
    )
