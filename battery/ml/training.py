"""Matched CPU training and out-of-sample metrics. No file or repository access."""

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from pydantic import Field

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.provenance import ArtifactRef
from battery.ml.balancing import Balancer
from battery.ml.datasets import Preprocessing, SplitSpec, Trajectories, fit_preprocessing
from battery.ml.neural_operators import DeepONet, NeuralOperatorSpec
from battery.simulation.sensitivities import Response


class TrainingSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    model: NeuralOperatorSpec
    optimizer: Literal["Adam"] = "Adam"
    epochs: int = Field(default=500, ge=1, strict=True)
    learning_rate: float = Field(default=0.003, gt=0)
    seed: int = Field(default=42, ge=0, strict=True)
    jacobian_weight: float = Field(default=0, ge=0)


class ModelArtifact(DomainModel):
    training_id: NonBlankText
    dataset_manifest: ArtifactRef
    spec: TrainingSpec
    preprocessing: Preprocessing
    weights: ArtifactRef
    elapsed_s: float
    final_loss: float


@dataclass(frozen=True)
class TrainingRun:
    model: DeepONet
    elapsed_s: float
    final_loss: float


class PredictionMetrics(DomainModel):
    voltage_rmse_v: float
    jacobian_relative_error: float
    fisher_relative_error: float
    forward_s: float


def train(
    data: Trajectories,
    split: SplitSpec,
    spec: TrainingSpec,
    *,
    balance_method: str | None = None,
    history: list[dict[str, object]] | None = None,
) -> TrainingRun:
    """Fit voltage and optionally its log-parameter Jacobian.

    The original pilot and artifact format use the fixed scalar objective.
    Pass an empty list for per-epoch diagnostics. Adaptive experiments must
    record the method alongside the original spec when saving their results.
    The physics-derived Jacobian anchors annealing and the curriculum.
    """
    scale = fit_preprocessing(data, split)
    if (spec.model.sensors, spec.model.coordinates) != (len(data.time_s), data.q.shape[1]):
        raise ValueError("model dimensions must match the manifest")
    start = perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(spec.seed)
        model = DeepONet(spec.model, scale).double()
    opt = torch.optim.Adam(model.parameters(), lr=spec.learning_rate)
    policy = None
    if balance_method is not None or history is not None:
        weights = {"voltage": 1.0}
        if spec.jacobian_weight:
            weights["jacobian"] = spec.jacobian_weight
        policy = Balancer(
            "fixed" if balance_method is None else balance_method,
            weights,
            ("jacobian",) if spec.jacobian_weight else (),
            spec.epochs,
            spec.seed,
        )
    rows = list(split.train)
    current, q, v, j = [
        torch.as_tensor(a[rows], dtype=torch.float64)
        for a in (data.current_a, data.q, data.voltage_v, data.jacobian_v)
    ]
    time = torch.as_tensor(data.time_s, dtype=torch.float64)
    for epoch in range(spec.epochs):
        opt.zero_grad()
        prediction = model(current, q, time)
        losses = {"voltage": ((prediction - v) / scale.voltage_scale_v).square().mean()}
        if spec.jacobian_weight:
            diff = model.jacobian(current, q, time) - j
            losses["jacobian"] = (diff / scale.jacobian_scale_v).square().mean()
        if policy is None:
            loss = losses["voltage"]
            if spec.jacobian_weight:
                loss = loss + spec.jacobian_weight * losses["jacobian"]
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            final_loss = loss.item()
        else:
            row = policy.backward(
                losses,
                model.parameters(),
                epoch,
                record=history is not None or epoch == spec.epochs - 1,
            )
            if row:
                final_loss = row["weighted_loss"]
            if history is not None:
                history.append({"method": policy.method, **row})
        opt.step()
    return TrainingRun(model.eval(), perf_counter() - start, final_loss)


def surrogate_response(model: DeepONet, current_a: np.ndarray, time_s: np.ndarray) -> Response:
    current = torch.as_tensor(current_a, dtype=torch.float64)
    time = torch.as_tensor(time_s, dtype=torch.float64)
    if current.shape != (model.spec.sensors,) or time.shape != current.shape:
        raise ValueError("incompatible sensor grid")

    @torch.no_grad()
    def response(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta = torch.as_tensor(q, dtype=torch.float64)
        return model(current, theta, time).numpy(), model.jacobian(
            current[None], theta[None], time
        )[0].numpy()

    return response


def evaluate(model: DeepONet, data: Trajectories, row: int, noise_sd_v: float) -> PredictionMetrics:
    if not np.isfinite(noise_sd_v) or noise_sd_v <= 0:
        raise ValueError("positive finite noise required")
    current, q, t = [
        torch.as_tensor(a, dtype=torch.float64)
        for a in (data.current_a[row], data.q[row], data.time_s)
    ]
    with torch.no_grad():
        start = perf_counter()
        v = model(current, q, t).numpy()
        elapsed = perf_counter() - start
        j = model.jacobian(current[None], q[None], t)[0].numpy()
    truth = data.jacobian_v[row]
    fisher = truth.T @ truth / noise_sd_v**2
    if not np.linalg.norm(fisher):
        raise ValueError("relative metrics undefined for zero sensitivities")
    return PredictionMetrics(
        voltage_rmse_v=np.sqrt(np.mean((v - data.voltage_v[row]) ** 2)),
        jacobian_relative_error=np.linalg.norm(j - truth) / np.linalg.norm(truth),
        fisher_relative_error=np.linalg.norm(j.T @ j / noise_sd_v**2 - fisher)
        / np.linalg.norm(fisher),
        forward_s=elapsed,
    )
