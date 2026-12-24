"""A DeepONet with a shared time trunk and a current/profile parameter branch."""

from typing import Literal

import torch
from pydantic import Field
from torch import nn

from battery.domain.base import DomainModel
from battery.ml.datasets import Preprocessing


class NeuralOperatorSpec(DomainModel):
    architecture: Literal["DeepONet"] = "DeepONet"
    architecture_version: Literal["1.0"] = "1.0"
    width: int = Field(default=48, ge=2, strict=True)
    sensors: int = Field(ge=2, strict=True)
    coordinates: int = Field(ge=1, strict=True)


def _network(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, width),
    )


class DeepONet(nn.Module):
    """Inputs [batch, sensors], [batch, coordinates], [time]. Outputs volts."""

    def __init__(self, spec: NeuralOperatorSpec, scale: Preprocessing) -> None:
        super().__init__()
        self.spec = spec
        self.scale = scale
        self.branch = _network(spec.sensors + spec.coordinates, spec.width)
        self.trunk = _network(1, spec.width)

    def forward(
        self, current_a: torch.Tensor, q: torch.Tensor, time_s: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat((current_a / self.scale.current_scale_a, q), dim=-1)
        trunk = self.trunk((2 * time_s / self.scale.duration_s - 1)[:, None])
        return self.scale.voltage_mean_v + self.scale.voltage_scale_v * (self.branch(x) @ trunk.T)

    def jacobian(
        self, current_a: torch.Tensor, q: torch.Tensor, time_s: torch.Tensor
    ) -> torch.Tensor:
        # Forward mode needs one tangent per parameter, far fewer than the time samples.
        derivative = torch.func.jacfwd(self.forward, argnums=1)
        return torch.vmap(derivative, in_dims=(0, 0, None))(current_a, q, time_s)
