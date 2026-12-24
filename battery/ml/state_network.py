"""Pointwise DFN minus SPMe voltage regression. Input history is causal."""

import numpy as np
import torch
from torch import Tensor, nn

SEEDS = (17, 29, 43)
EPOCHS = 1500
CHANNELS = 18
STATE_COUNT = 6


class StateResidual(nn.Module):
    """Same parameters and initialization in both arms. Mask after standardization."""

    def __init__(self, states: bool) -> None:
        super().__init__()
        self.register_buffer("center", torch.zeros(CHANNELS))
        self.register_buffer("scale", torch.ones(CHANNELS))
        self.states = states
        self.layers = nn.Sequential(
            nn.Linear(CHANNELS, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        scaled = (x - self.center) / self.scale
        if not self.states:
            scaled = torch.cat(
                (scaled[..., :-STATE_COUNT], torch.zeros_like(scaled[..., -STATE_COUNT:])), dim=-1
            )
        return self.layers(scaled).squeeze(-1)


def train(
    features: np.ndarray,
    spme_v: np.ndarray,
    dfn_v: np.ndarray,
    *,
    states: bool,
    seed: int,
    device: str,
    epochs: int = EPOCHS,
) -> StateResidual:
    if (
        features.ndim != 3
        or features.shape[-1] != CHANNELS
        or features.shape[:2] != spme_v.shape
        or spme_v.shape != dfn_v.shape
        or not np.array_equal(features[:, :, 11], spme_v)
        or not np.isfinite(features).all()
        or not np.isfinite(dfn_v).all()
        or epochs < 1
    ):
        raise ValueError("invalid training traces or epochs")
    torch.manual_seed(seed)
    model = StateResidual(states).to(device)
    x = torch.as_tensor(features.reshape(-1, CHANNELS), device=device, dtype=torch.float32)
    y = torch.as_tensor(1000 * (dfn_v - spme_v).ravel(), device=device, dtype=torch.float32)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0, correction=0).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - y).square().mean()
        loss.backward()
        optimizer.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    return model.cpu().eval()
