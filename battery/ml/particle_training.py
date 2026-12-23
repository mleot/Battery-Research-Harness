"""Batched independent DeepONets for the negative particle. Standalone for Colab."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Training:
    steps: int
    points: int
    width: int
    time_std: float
    counts: tuple[int, ...] = (1, 10, 100)
    weights: tuple[float, ...] = (1.0, 100.0)
    seeds: tuple[int, ...] = (41, 42, 43)

    def __post_init__(self) -> None:
        if (
            min(self.steps, self.points, self.width) < 1
            or not self.seeds
            or not self.counts
            or min(self.counts) < 1
        ):
            raise ValueError("positive dimensions and nonempty training sets required")
        if not self.weights or any(
            not np.isfinite(w) or w <= 0 for w in (*self.weights, self.time_std)
        ):
            raise ValueError("positive finite scales required")

    def arms(self) -> list[tuple[str, int, float]]:
        return [("physics", 0, 0.0)] + [
            (mode, count, w)
            for count in self.counts
            for mode, w in [("data", 1.0), *(("hybrid", weight) for weight in self.weights)]
        ]


class Operators(nn.Module):
    """Each leading row is a distinct model. Pair the initial values across loss arms."""

    def __init__(self, spec: Training) -> None:
        super().__init__()
        width = spec.width
        copies = len(spec.arms())
        generators = [torch.Generator().manual_seed(s) for s in spec.seeds]

        def draw(inputs: int, outputs: int) -> Tensor:
            return torch.stack(
                [torch.randn(inputs, outputs, generator=g) for g in generators]
            ).repeat_interleave(copies, dim=0)

        def matrix(inputs: int) -> nn.Parameter:
            return nn.Parameter(draw(inputs, width) / inputs**0.5)

        self.register_buffer("a", draw(1, width))
        self.register_buffer("b", draw(1, width) * spec.time_std)
        self.radial_in = matrix(width)
        self.radial_out = matrix(width)
        self.time_in = matrix(2 * width)
        self.time_out = matrix(width)
        # Constant-D superposition is exact. A bias-free branch enforces the rest solution.
        self.branch = nn.Parameter(torch.zeros(len(generators) * copies, 601, width))

    def radial(self, r: Tensor) -> Tensor:
        return ((r * self.a).cos() @ self.radial_in).tanh() @ self.radial_out

    def temporal(self, t: Tensor) -> Tensor:
        phase = t * self.b
        features = torch.cat((phase.cos(), phase.sin()), dim=-1)
        return t * ((features @ self.time_in).tanh() @ self.time_out)

    def field(self, currents: Tensor, r: Tensor, t: Tensor) -> Tensor:
        """Cartesian product of profiles, radii and times for each model."""
        branch = currents @ self.branch
        space = branch[:, :, None, :] * self.radial(r)[:, None, :, :]
        return space @ self.temporal(t).transpose(1, 2)[:, None, :, :]


def _differentiate(fn: Callable[[Tensor], Tensor], x: Tensor) -> tuple[Tensor, Tensor]:
    # Each output row depends only on its coordinate, so a single JVP suffices.
    return torch.func.jvp(fn, (x,), (torch.ones_like(x),))


def residuals(
    model: Operators, currents: Tensor, r: Tensor, t: Tensor, alpha: float, beta: float
) -> tuple[Tensor, Tensor]:
    """Dimensionless diffusion and surface flux at paired interior points and times."""
    radial, dr = _differentiate(model.radial, r)
    _, drr = _differentiate(lambda x: _differentiate(model.radial, x)[1], r)
    temporal, dt = _differentiate(model.temporal, t)
    _, surface = _differentiate(model.radial, torch.ones_like(r[:1]))
    diffusion = radial * dt - alpha * (drr + 2 * dr / r) * temporal
    branch = currents @ model.branch
    pde = branch @ diffusion.transpose(1, 2)
    seconds = t.flatten() * 600
    left = seconds.long().clamp(max=599)
    current = currents[:, left] + (currents[:, left + 1] - currents[:, left]) * (seconds - left)
    flux = branch @ (surface * temporal).transpose(1, 2) - beta * current
    return pde, flux


def collocation(points: int, device: str) -> tuple[Tensor, Tensor]:
    """Hammersley points with the singular center and zero time excluded."""
    i = np.arange(1, points + 1)
    reverse = sum(((i >> bit) & 1) * 2.0 ** (-bit - 1) for bit in range(points.bit_length()))
    r = torch.tensor(reverse, dtype=torch.float32, device=device)
    t = (torch.arange(points, device=device) + 0.5) / points
    return r[:, None], t[:, None]


def train(
    spec: Training,
    virtual: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    constants: tuple[float, float],
    device: str,
) -> dict[str, np.ndarray]:
    if (
        len(x) < max(spec.counts)
        or x.shape != (len(x), 601)
        or y.shape != (len(x), 21, 601)
        or virtual.shape != (len(virtual), 601)
        or len(virtual) < 4
    ):
        raise ValueError("insufficient or misaligned profiles")
    model = Operators(spec).to(device)
    arms = spec.arms() * len(spec.seeds)
    physics = [i for i, (mode, _, _) in enumerate(arms) if mode != "data"]
    supervised = [i for i, (mode, _, _) in enumerate(arms) if mode != "physics"]
    weights = torch.tensor([arms[i][2] for i in supervised], device=device)
    counts = torch.tensor([arms[i][1] for i in supervised], device=device)[:, None]
    # Full batches through 10 labels, one tenth thereafter. Pad smaller batches with zero weight.
    batch = torch.where(counts <= 10, counts, (counts // 10).clamp(min=1))
    positions = torch.arange(
        max(c if c <= 10 else max(1, c // 10) for c in spec.counts), device=device
    )[None, :]
    mask = (positions < batch) / batch
    x_train = torch.tensor(x, device=device, dtype=torch.float32)
    y_train = torch.tensor(y, device=device, dtype=torch.float32)
    pool = torch.tensor(virtual, device=device, dtype=torch.float32)
    rng = torch.Generator(device=device).manual_seed(5821)
    r, t = collocation(spec.points, device)
    radii = torch.linspace(0, 1, 21, device=device)[:, None]
    times = torch.linspace(0, 1, 601, device=device)[:, None]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for step in range(spec.steps):
        if step % max(1, spec.steps // 10) == 0:
            optimizer.param_groups[0]["lr"] = 0.001 * 0.8 ** (step * 10 / spec.steps)
        optimizer.zero_grad(set_to_none=True)
        currents = pool[torch.randint(len(pool), (4,), generator=rng, device=device)]
        pde, flux = residuals(model, currents, r, t, *constants)
        physics_loss = 0.1 * pde[physics].square().mean((1, 2)) + flux[physics].square().mean(
            (1, 2)
        )
        # Paired label draws across arms. Physics-only never enters the supervised objective.
        random = torch.rand(positions.shape, device=device, generator=rng)
        idx = torch.where(counts <= 10, positions % counts, (random * counts).long())
        branch = torch.bmm(x_train[idx], model.branch[supervised])
        space = branch[:, :, None, :] * model.radial(radii)[supervised, None, :, :]
        predicted = space @ model.temporal(times)[supervised, None, :, :].transpose(-1, -2)
        mse = (predicted - y_train[idx]).square().mean((-1, -2))
        data_loss = (mse * mask).sum(1)
        loss = physics_loss.sum() + (weights * data_loss).sum()
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss in particle sweep")
    return {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
