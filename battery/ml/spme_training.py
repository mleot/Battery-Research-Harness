"""Paired salt operators with optional finite-volume residual and voltage supervision."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Training:
    steps: int = 3000
    counts: tuple[int, ...] = (1, 8, 64)
    seeds: tuple[int, ...] = (113, 127, 139)
    physics_weight: float = 10.0
    voltage_weight: float = 1.0

    def __post_init__(self) -> None:
        if (
            self.steps < 1
            or not self.counts
            or min(self.counts) < 1
            or not self.seeds
            or not np.isfinite([self.physics_weight, self.voltage_weight]).all()
            or self.physics_weight <= 0
            or self.voltage_weight < 0
        ):
            raise ValueError("invalid sweep dimensions or loss weights")

    def arms(self) -> list[tuple[str, int]]:
        return [("physics", 0)] + [(mode, n) for n in self.counts for mode in ("data", "hybrid")]


def remainder(salt: Tensor, left: Tensor) -> Tensor:
    """Integrate the excess harmonic face gradient, in units of 1 mol/L."""
    d = (8.794 * salt.square() - 39.72 * salt + 48.62) / (8.794 - 39.72 + 48.62)
    ratio = 1 / (left / d[..., :-1] + (1 - left) / d[..., 1:])
    return nn.functional.pad(((ratio - 1) * salt.diff(dim=-1)).cumsum(-1), (1, 0))


def residual(correction: Tensor, z: Tensor, arrays: dict[str, Tensor]) -> Tensor:
    """Exponential time discretization of the exact nonlinear SPMe salt balance."""
    g = remainder(1 + z + correction, arrays["left"])
    return (
        correction[..., 1:, :]
        - correction[..., :-1, :] @ arrays["step"].T
        - g[..., :-1, :] @ arrays["start"].T
        - g[..., 1:, :] @ arrays["end"].T
    )


def train(arrays: dict[str, np.ndarray], spec: Training, device: str) -> dict[str, np.ndarray]:
    if len(arrays["x"]) < max(spec.counts) or len(arrays["virtual_x"]) < 4:
        raise ValueError("insufficient labels or virtual forcing")
    batch = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in arrays.items()}
    arms = spec.arms() * len(spec.seeds)
    physics = [i for i, (mode, _) in enumerate(arms) if mode != "data"]
    supervised = [i for i, (mode, _) in enumerate(arms) if mode != "physics"]
    counts = torch.tensor([arms[i][1] for i in supervised], device=device)[:, None]
    init = torch.stack(
        [
            torch.randn((36, 48), generator=torch.Generator().manual_seed(seed)) / 6
            for seed in spec.seeds
        ]
    )
    branch = nn.Parameter(init.repeat_interleave(len(spec.arms()), dim=0).to(device))
    trunk = nn.Parameter(torch.zeros(len(arms), 48, 60, device=device))
    optimizer = torch.optim.Adam([branch, trunk], lr=0.004)
    rng = torch.Generator(device=device).manual_seed(6811)

    def predict(x: Tensor, indices: list[int]) -> Tensor:
        hidden = (x @ branch[indices, None, :, :]).tanh()
        delta = 0.04 * (hidden @ trunk[indices, None, :, :])
        return delta - (delta @ batch["mass"])[..., None]

    for step in range(spec.steps):
        if step % max(1, spec.steps // 10) == 0:
            optimizer.param_groups[0]["lr"] = 0.004 * 0.7 ** (step * 10 / spec.steps)
        optimizer.zero_grad(set_to_none=True)
        virtual = torch.randint(len(batch["virtual_x"]), (4,), device=device, generator=rng)
        dc = predict(batch["virtual_x"][virtual], physics)
        pde = residual(dc, batch["virtual_z"][virtual], batch)
        loss = spec.physics_weight * (pde / 0.01).square().mean((1, 2, 3)).sum()
        # Pair all supervised draws. The physics-only parameter block sees no labels.
        idx = (counts * torch.rand((1, 4), device=device, generator=rng)).long()
        delta = predict(batch["x"][idx], supervised)
        state = 1 + batch["z"][idx] + delta - batch["salt"][idx]
        volts = (batch["base"][idx] - batch["voltage"][idx]) + (batch["gradient"][idx] * delta).sum(
            -1
        )
        loss = loss + (state / 0.01).square().mean((1, 2, 3)).sum()
        loss = loss + spec.voltage_weight * (volts / 0.0005).square().mean((1, 2)).sum()
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite nonlinear SPMe loss")
    return dict(branch=branch.detach().cpu().numpy(), trunk=trunk.detach().cpu().numpy())
