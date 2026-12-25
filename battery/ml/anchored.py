"""Current-conditioned voltage expansion with a hard SPMe value and tangent."""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import torch
from pydantic import Field, model_validator
from torch import Tensor, nn

from battery.domain.base import DomainModel
from battery.ml.balancing import Balancer
from battery.ml.datasets import Family
from battery.ml.pilot import protocol
from battery.simulation.inference import ParameterFitSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import Response
from battery.simulation.solver import Simulator


class OperatorStudy(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    seed: int = Field(default=14159, ge=0, strict=True)
    per_profile: int = Field(default=24, ge=4, strict=True)
    test_draws: int = Field(default=4, ge=1, strict=True)
    epochs: int = Field(default=600, ge=1, strict=True)
    slope_weight: float = Field(default=0.04, gt=0)
    train_factors: tuple[float, ...] = (0.75, 0.85, 0.95, 1.05)
    test_factor: float = Field(default=0.90, gt=0)
    fit: ParameterFitSpec = ParameterFitSpec(starts=((0.0,) * 4, (-0.15, 0.15, -0.15, 0.15)))

    @model_validator(mode="after")
    def _validate_design(self) -> Self:
        if (
            not self.train_factors
            or len(set(self.train_factors)) != len(self.train_factors)
            or not min(self.train_factors) < self.test_factor < max(self.train_factors)
            or min(self.train_factors) <= 0
            or any(np.isclose(self.test_factor, self.train_factors))
            or len(self.fit.starts[0]) != 4
        ):
            raise ValueError(
                "require distinct positive factors bracketing a held-out amplitude and four coordinates"
            )
        return self


@dataclass(frozen=True)
class Anchor:
    current_a: np.ndarray
    voltage_v: np.ndarray
    jacobian_v: np.ndarray

    @classmethod
    def from_solver(cls, sim: Simulator) -> "Anchor":
        if sim.coordinates != COORDINATES or sim.spec.model.family != "SPMe":
            raise ValueError("expected an SPMe anchor in pilot parameter order")
        return cls(np.asarray(sim.spec.experiment.current_a), *sim.response(np.zeros(4)))

    def linear(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.voltage_v + self.jacobian_v @ q, self.jacobian_v


@dataclass(frozen=True)
class TrainingSet:
    currents_a: np.ndarray
    q: np.ndarray
    residual_mv: np.ndarray
    derivative_mv: np.ndarray


def generate_training(spec: OperatorStudy) -> TrainingSet:
    rng = np.random.default_rng(spec.seed)
    rows = []
    families: tuple[Family, ...] = ("pulse", "wave")
    for family in families:
        for factor in spec.train_factors:
            sim = Simulator(protocol(family, factor), COORDINATES)
            anchor = Anchor.from_solver(sim)
            for q in rng.uniform(-spec.fit.log_bound, spec.fit.log_bound, (spec.per_profile, 4)):
                voltage, jac = sim.response(q)
                base, slope = anchor.linear(q)
                rows.append((anchor.current_a, q, 1000 * (voltage - base), 1000 * (jac - slope)))
    return TrainingSet(*map(np.stack, zip(*rows, strict=True)))


class ResidualOperator(nn.Module):
    """Predict per-electrode nonlinear coefficients for this fixed time grid."""

    def __init__(self, knots: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(knots, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, knots * 14)
        )

    def forward(self, current_a: Tensor, q: Tensor) -> Tensor:
        # u is the change in log diffusion timescale R²/D, r in log radius.
        # Every term vanishes to first order at nominal parameters.
        r = q[..., 2:] / 0.25
        u = (2 * q[..., 2:] - q[..., :2]) / 0.5
        phi = torch.cat((u * u, r * r, u * r, u**3, r**3, u * u * r, u * r * r), dim=-1)
        coeff = self.branch(current_a / 6).unflatten(-1, (-1, 14))
        return (coeff * phi.unsqueeze(-2)).sum(-1)

    def bind(self, anchor: Anchor) -> Response:
        current = torch.as_tensor(anchor.current_a, dtype=torch.float64)
        self.cpu().double().eval()

        def residual(q: Tensor) -> Tensor:
            return self(current, q) * 0.001

        def response(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if np.shape(q) != (4,) or not np.isfinite(q).all():
                raise ValueError("expected four finite log coordinates")
            base, slope = anchor.linear(q)
            with torch.no_grad():
                x = torch.as_tensor(q, dtype=torch.float64)
                return base + residual(x).numpy(), slope + torch.func.jacfwd(residual)(x).numpy()

        return response


def train_operator(
    data: TrainingSet,
    spec: OperatorStudy,
    *,
    derivatives: bool,
    device: str,
    balance_method: str | None = None,
    by_coordinate: bool = False,
    history: list[dict] | None = None,
    record_every: int = 1,
) -> ResidualOperator:
    """Fit the anchored residual. The uninstrumented path keeps its original scalar loss.

    Opt in with a balancing method or an output list. For separate Jacobian columns,
    divide the original weight evenly so the fixed objective is unchanged.
    """
    if (
        data.currents_a.ndim != 2
        or not data.currents_a.size
        or data.q.shape != (len(data.currents_a), len(COORDINATES))
        or data.residual_mv.shape != data.currents_a.shape
    ):
        raise ValueError("expected aligned current, log coordinates and voltage residuals")
    if type(record_every) is not int or record_every < 1:
        raise ValueError("expected positive diagnostic sampling interval")
    if by_coordinate and not derivatives:
        raise ValueError("coordinate objectives require derivative training")
    if derivatives and not 0 < spec.slope_weight <= float(np.finfo(np.float32).max):
        raise ValueError("a positive finite Jacobian weight is required")
    policy = None
    if balance_method is not None or history is not None or by_coordinate:
        names = (COORDINATES if by_coordinate else ("jacobian",)) if derivatives else ()
        weights = {"voltage": 1.0, **{k: spec.slope_weight / len(names) for k in names}}
        policy = Balancer(
            "fixed" if balance_method is None else balance_method,
            weights,
            names,
            spec.epochs,
            spec.seed,
        )
    torch.manual_seed(spec.seed)
    model = ResidualOperator(data.currents_a.shape[1]).to(device)
    current, q, v, j = (
        torch.tensor(a, dtype=torch.float32, device=device) for a in vars(data).values()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, spec.epochs)
    jacobian = torch.vmap(torch.func.jacfwd(model, argnums=1))
    if derivatives and j.shape != (*v.shape, len(COORDINATES)):
        raise ValueError("expected one Jacobian column per log parameter")
    if not all(
        torch.isfinite(t).all() for t in ((current, q, v, j) if derivatives else (current, q, v))
    ):
        raise ValueError("non-finite operator inputs or targets")
    for epoch in range(spec.epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(current, q) - v).square().mean()
        if derivatives:
            squared = (jacobian(current, q) - j).square()
        if policy is None:
            if derivatives:
                loss = loss + spec.slope_weight * squared.mean()
            loss.backward()
        else:
            terms = {"voltage": loss}
            if by_coordinate:
                terms.update({name: squared[..., i].mean() for i, name in enumerate(COORDINATES)})
            elif derivatives:
                terms["jacobian"] = squared.mean()
            record = history is not None and (epoch % record_every == 0 or epoch == spec.epochs - 1)
            row = policy.backward(terms, model.parameters(), epoch, record=record)
            if record and history is not None:
                history.append(
                    dict(method=policy.method, lr=optimizer.param_groups[0]["lr"], **row)
                )
        optimizer.step()
        schedule.step()
    if not torch.isfinite(loss) or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("non-finite operator training loss or parameters")
    return model
