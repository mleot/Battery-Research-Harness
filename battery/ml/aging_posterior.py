"""One-parameter voltage inversion. All methods use the same bounded log-uniform prior."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.special import softmax
from torch import nn


@dataclass(frozen=True)
class Posterior:
    """A piecewise uniform density in natural log parameter space."""

    edges: np.ndarray
    mass: np.ndarray

    def quantile(self, probability: float) -> float:
        if not 0 < probability < 1:
            raise ValueError("Interior probability required")
        return float(np.interp(probability, np.r_[0.0, self.mass.cumsum()], self.edges))


class VoltageGrid:
    """Linear interpolation between simulated voltages at increasing log parameters."""

    def __init__(self, log_parameter: np.ndarray, voltage_v: np.ndarray, noise_v: float):
        if (
            log_parameter.ndim != 1
            or len(log_parameter) < 2
            or not np.isfinite(log_parameter).all()
            or np.any(np.diff(log_parameter) <= 0)
            or voltage_v.ndim != 2
            or len(voltage_v) != len(log_parameter)
            or not voltage_v.shape[1]
            or not np.isfinite(voltage_v).all()
            or np.any(np.linalg.norm(np.diff(voltage_v, axis=0), axis=1) == 0)
            or not 0 < noise_v < np.inf
        ):
            raise ValueError(
                "Need finite increasing log grid, distinct adjacent traces and positive noise"
            )
        self.nodes = log_parameter.copy()
        self.traces = voltage_v.copy()
        self.noise_v = noise_v
        self._curve = interp1d(self.nodes, self.traces, axis=0, bounds_error=True)

    def interpolate(self, log_parameter: float) -> np.ndarray:
        return self._curve(log_parameter)

    def check(self, observed_v: np.ndarray) -> None:
        if observed_v.shape != self.traces.shape[1:] or not np.isfinite(observed_v).all():
            raise ValueError("Expected one complete finite voltage trace")

    def least_squares(self, observed_v: np.ndarray) -> float:
        """Project onto every segment, including endpoints, and choose the best fit."""
        self.check(observed_v)
        delta = np.diff(self.traces, axis=0)
        residual = observed_v - self.traces[:-1]
        fraction = np.clip((residual * delta).sum(1) / (delta**2).sum(1), 0, 1)
        best = np.linalg.norm(residual - fraction[:, None] * delta, axis=1).argmin()
        return float(self.nodes[best] + fraction[best] * np.diff(self.nodes)[best])

    def bayesian(self, observed_v: np.ndarray) -> Posterior:
        """Midpoint quadrature for independent Gaussian voltage noise."""
        self.check(observed_v)
        edges = np.linspace(self.nodes[0], self.nodes[-1], 4097)
        residual = (observed_v - self._curve((edges[1:] + edges[:-1]) / 2)) / self.noise_v
        return Posterior(edges, softmax(-0.5 * (residual**2).sum(1)))

    def train(self, seed: int, steps: int = 1200) -> "NeuralPosterior":
        """Train a categorical conditional density on fresh noisy prior draws."""
        if steps < 1:
            raise ValueError("Need a positive training budget")
        bins = 96
        edges = np.linspace(self.nodes[0], self.nodes[-1], bins + 1)
        center = self.traces.mean(axis=0)
        scale = np.hypot(self.traces.std(axis=0), self.noise_v)
        rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            network = nn.Sequential(
                nn.Linear(len(center), 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, bins),
            )
        optimizer = torch.optim.Adam(network.parameters(), lr=0.004)
        for _ in range(steps):
            u = rng.random(256)
            traces = self._curve(edges[0] + u * (edges[-1] - edges[0]))
            traces += rng.normal(0, self.noise_v, size=traces.shape)
            logits = network(torch.tensor((traces - center) / scale, dtype=torch.float32))
            loss = nn.functional.cross_entropy(logits, torch.tensor((u * bins).astype(np.int64)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return NeuralPosterior(self, network.eval(), edges, center, scale)


@dataclass(frozen=True)
class NeuralPosterior:
    grid: VoltageGrid
    network: nn.Module
    edges: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @torch.no_grad()
    def predict(self, observed_v: np.ndarray) -> Posterior:
        self.grid.check(observed_v)
        x = torch.tensor((observed_v - self.center) / self.scale, dtype=torch.float32)
        logits = self.network(x).double().numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite posterior logits")
        return Posterior(self.edges, softmax(logits))
