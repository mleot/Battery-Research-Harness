"""Whole-cell held-out forecasts from causal spectra and thermal histories."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from pydantic import Field
from torch import Tensor, nn

from battery.domain.base import DomainModel


class AgingSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    history: int = Field(default=16, ge=2, strict=True)
    horizon: int = Field(default=20, ge=1, strict=True)
    epochs: int = Field(default=80, ge=1, strict=True)
    seed: int = Field(default=812, ge=0, strict=True)
    recovery_tolerance: float = Field(default=0.0005, ge=0)
    monotonic_weight: float = Field(default=25, ge=0)
    curvature_weight: float = Field(default=10, ge=0)


@dataclass(frozen=True)
class AgingFold:
    train: np.ndarray
    test: int
    windows: np.ndarray
    targets: np.ndarray
    persistence: np.ndarray
    center: np.ndarray
    scale: np.ndarray


def prepare_fold(
    indicators: np.ndarray, capacity_ah: np.ndarray, test: int, spec: AgingSpec
) -> AgingFold:
    """Forecast capacity relative to the first history, using train-only feature moments."""
    h = spec.history
    if (
        indicators.ndim != 3
        or indicators.shape[:2] != capacity_ah.shape
        or len(indicators) < 2
        or not 0 <= test < len(indicators)
        or capacity_ah.shape[1] < h + spec.horizon + 2
        or not indicators.shape[-1]
        or not np.isfinite(indicators).all()
        or not np.isfinite(capacity_ah).all()
        or np.any(capacity_ah <= 0)
    ):
        raise ValueError("invalid cell histories, horizon or held-out index")
    train = np.delete(np.arange(len(indicators)), test)
    # The baseline is available by the first forecast and never uses late-life data.
    relative = indicators[:, : -spec.horizon] - indicators[:, :h].mean(1, keepdims=True)
    center = relative[train].mean((0, 1))
    scale = relative[train].std((0, 1))
    scale = np.where(scale > 1e-12, scale, 1.0)
    normalized = (relative - center) / scale
    windows = np.lib.stride_tricks.sliding_window_view(normalized, h, axis=1).swapaxes(-1, -2)
    retention = capacity_ah / capacity_ah[:, :h].mean(1, keepdims=True)
    return AgingFold(
        train,
        test,
        windows,
        retention[:, h - 1 + spec.horizon :],
        retention[:, h - 1 : -spec.horizon],
        center,
        scale,
    )


class ForecastGRU(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, 24), nn.Tanh())
        self.gru = nn.GRU(24, 32, batch_first=True)
        self.readout = nn.Linear(32, 1)

    def forward(self, x: Tensor, latest: Tensor | None = None) -> Tensor:
        cells, origins, steps, features = x.shape
        _, hidden = self.gru(self.encoder(x.reshape(-1, steps, features)))
        raw = self.readout(hidden[-1]).reshape(cells, origins)
        if latest is None:
            return 1 + 0.1 * raw
        # Predict a nonnegative horizon loss with a one percentage point scale.
        return latest - 0.01 * nn.functional.softplus(raw)


def shape_penalty(prediction: Tensor, spec: AgingSpec) -> Tensor:
    """Soft penalties within each cell. Allow small reversible recoveries."""
    if prediction.ndim != 2 or prediction.shape[1] < 3:
        raise ValueError("require ordered forecasts for each cell")
    delta = prediction.diff(dim=1)
    return (
        spec.monotonic_weight * (delta - spec.recovery_tolerance).relu().square().mean()
        + spec.curvature_weight * delta.diff(dim=1).square().mean()
    )


class ForecastScore(DomainModel):
    rmse_pp: float
    mae_pp: float
    increasing_fraction: float


def evaluate_forecast(actual: np.ndarray, predicted: np.ndarray, spec: AgingSpec) -> ForecastScore:
    if actual.ndim != 1 or predicted.shape != actual.shape or len(actual) < 2:
        raise ValueError("unaligned forecast")
    error = 100 * (predicted - actual)
    return ForecastScore(
        rmse_pp=np.sqrt(np.mean(error**2)),
        mae_pp=np.mean(abs(error)),
        increasing_fraction=np.mean(np.diff(predicted) > spec.recovery_tolerance),
    )


def train_forecast(
    fold: AgingFold, spec: AgingSpec, *, regularized: bool, device: str, fade: bool = False
) -> tuple[ForecastGRU, np.ndarray]:
    torch.manual_seed(spec.seed + fold.test)
    model = ForecastGRU(fold.windows.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    x = torch.tensor(fold.windows[fold.train], device=device, dtype=torch.float32)
    y = torch.tensor(fold.targets[fold.train], device=device, dtype=torch.float32)
    latest = torch.tensor(fold.persistence, device=device, dtype=torch.float32) if fade else None
    for _ in range(spec.epochs):
        optimizer.zero_grad(set_to_none=True)
        predicted = model(x, None if latest is None else latest[fold.train])
        loss = (predicted - y).square().mean()
        if regularized:
            loss = loss + shape_penalty(predicted, spec)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        test = torch.tensor(fold.windows[[fold.test]], device=device, dtype=torch.float32)
        prediction = model(test, None if latest is None else latest[[fold.test]])[0].cpu().numpy()
    return model, prediction
