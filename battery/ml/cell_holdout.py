"""Whole-cell transfer for the HNEI constant-current cohort. No data access here."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn

from battery.ml.balancing import METHODS, Balancer

TRAIN = "abceflnot"
VALIDATION = "gp"
TEST = "djs"
CYCLES = tuple(range(1, 352, 50))
TIMES = np.arange(0.0, 1201, 20)
SEEDS = (113, 127, 139)
ARMS = ("data", *METHODS)
STEPS = 600
RATE_A = 4.2
TAU_S = 60.0


@dataclass(frozen=True)
class Window:
    voltage_v: np.ndarray
    start: int
    stop: int
    min_current_a: float
    max_current_a: float
    max_gap_s: float


def discharge_window(time_s: np.ndarray, current_a: np.ndarray, voltage_v: np.ndarray) -> Window:
    """Interpolate from the first loaded sample. Source current is charge positive."""
    if time_s.ndim != 1 or not (time_s.shape == current_a.shape == voltage_v.shape):
        raise ValueError("expected aligned cycle vectors")
    if not np.isfinite(current_a).all():
        raise ValueError("invalid current")
    loaded = np.flatnonzero(current_a < -0.1)
    if not len(loaded):
        raise ValueError("missing discharge")
    start = loaded[0]
    t = time_s[start:] - time_s[start]
    # Limit all applicability checks to the evaluated interval and its right bracket.
    stops = np.flatnonzero(t >= TIMES[-1])
    if not len(stops):
        raise ValueError("truncated discharge")
    n = stops[0] + 1
    t = t[:n]
    v = voltage_v[start : start + n]
    i = current_a[start : start + n]
    if not np.isfinite([t, v]).all() or np.any(np.diff(t) <= 0) or np.any(np.diff(t) > 13):
        raise ValueError("invalid voltage, timestamps or discharge gap")
    if np.any(abs(i + RATE_A) > 0.05) or np.any((v < 2.9) | (v > 4.3)):
        raise ValueError("outside the HNEI discharge protocol")
    return Window(
        np.interp(TIMES, t, v),
        int(start),
        int(start + n),
        float(i.min()),
        float(i.max()),
        float(np.diff(t).max()),
    )


def cohort(rows: dict[str, np.ndarray], expected: str) -> np.ndarray:
    if not expected or len(set(expected)) != len(expected) or set(rows) != set(expected):
        raise ValueError("wrong cell identities")
    curves = np.stack([rows[k] for k in expected])
    if curves.shape != (len(expected), len(CYCLES), len(TIMES)) or not np.isfinite(curves).all():
        raise ValueError("invalid cohort")
    return curves


def features(cycles: tuple[int, ...]) -> np.ndarray:
    """Known protocol only. Zero throughput is the first recorded loaded point."""
    age, t = np.meshgrid((np.asarray(cycles) - 1) / 350, TIMES, indexing="ij")
    q = RATE_A * t / 3600
    polarization = -np.expm1(-t / TAU_S)
    return np.stack([age, q, polarization], axis=-1)


def basis(x: np.ndarray) -> np.ndarray:
    """Loaded intercept minus age, charge throughput and first-order polarization drops."""
    age, q, p = x.transpose(2, 0, 1)
    return np.stack([np.ones_like(q), -age, -q, -p, -age * q, -age * p], axis=-1)


def circuit(train_mean: np.ndarray) -> np.ndarray:
    """Constrain all drops to be nonnegative. No individual R/C identification."""
    design = basis(features(CYCLES))
    return nnls(design.reshape(-1, 6), train_mean.ravel())[0]


def network() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 1)
    )


@dataclass(frozen=True)
class Fit:
    method: str
    seed: int
    history: list[dict]
    weights: dict[str, np.ndarray]

    def predict(self) -> np.ndarray:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = network()
            model.load_state_dict({key: torch.from_numpy(v) for key, v in self.weights.items()})
            return (
                3.75
                + 0.25
                * model(torch.tensor(features(CYCLES), dtype=torch.float32)).squeeze(-1).numpy()
            )


def fit(rows: dict[str, np.ndarray], method: str, seed: int, steps: int = STEPS) -> Fit:
    """Same initialization and measurement budget for each arm. No evaluated-cell inputs."""
    train = cohort(rows, TRAIN)
    coefficients = circuit(train.mean(0))
    if method not in ARMS:
        raise ValueError("unknown arm")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    policy = Balancer(
        "fixed" if method == "data" else method,
        {"circuit": 0.0 if method == "data" else 1.0, "voltage": 1.0},
        ("circuit",),
        steps,
        seed,
    )
    # Additional cycle ages require no measured labels.
    x = features(tuple(range(1, 352, 25)))
    inputs = torch.tensor(x, dtype=torch.float32)
    drops = torch.tensor(np.diff(basis(x) @ coefficients, axis=1), dtype=torch.float32)
    targets = torch.tensor(train, dtype=torch.float32)
    history = []
    for step in range(steps):
        optimizer.zero_grad()
        voltage = 3.75 + 0.25 * model(inputs).squeeze(-1)
        # Fixed scales in volts. Differences span one 20 s sample interval.
        losses = {
            "circuit": ((voltage.diff(dim=1) - drops) / 0.01).square().mean(),
            "voltage": ((voltage[::2] - targets) / 0.05).square().mean(),
        }
        record = step % 50 == 0 or step == steps - 1
        row = policy.backward(losses, model.parameters(), step, record=record)
        if record:
            history.append(row)
        optimizer.step()
    return Fit(
        method, seed, history, {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    )


def score(prediction: np.ndarray, rows: dict[str, np.ndarray], ids: str) -> dict:
    actual = cohort(rows, ids)
    if prediction.shape != actual.shape[1:] or not np.isfinite(prediction).all():
        raise ValueError("invalid prediction grid")
    error = 1000 * (prediction - actual)
    rms = np.sqrt(np.mean(error**2, axis=(1, 2)))
    return dict(
        mean_rmse_mv=float(rms.mean()),
        cell_rmse_mv=dict(zip(ids, rms.tolist(), strict=True)),
        peak_mv=float(np.max(abs(error))),
        bias_mv=float(error.mean()),
    )


def select(
    predictions: dict[str, np.ndarray], validation: dict[str, np.ndarray]
) -> tuple[str, dict]:
    """Select a hybrid policy by validation macro RMSE, with a deterministic tie break."""
    scores = {m: score(predictions[m], validation, VALIDATION) for m in METHODS}
    return min(METHODS, key=lambda m: scores[m]["mean_rmse_mv"]), scores
