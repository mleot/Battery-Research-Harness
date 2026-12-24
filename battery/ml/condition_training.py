"""Standalone training code for local CPU or a Colab T4. No held-out labels."""

import numpy as np
import torch
from torch import nn

SEEDS = (83, 97, 109)
EPOCHS = 1400
WIDTH = 32
MODES = 4


def coefficients(reaction_a_m3: np.ndarray) -> np.ndarray:
    """First four nonconstant electrode cosine modes of the reaction distribution."""
    if reaction_a_m3.ndim != 4 or reaction_a_m3.shape[-2:] != (2, 20):
        raise ValueError("expected 20 reaction samples per electrode")
    grid = (np.arange(20) + 0.5) / 20
    basis = np.cos(np.pi * grid[:, None] * np.arange(1, MODES + 1))
    centered = reaction_a_m3 - reaction_a_m3.mean(-1, keepdims=True)
    return ((centered @ basis) / 10).reshape(*centered.shape[:2], 2 * MODES)


def train_member(
    x: np.ndarray, target: np.ndarray, seed: int, device: str, epochs: int = EPOCHS
) -> dict[str, np.ndarray]:
    if (
        x.ndim != 3
        or x.shape[-1] != 13
        or target.ndim != 3
        or x.shape[:2] != target.shape[:2]
        or not x.size
        or not np.isfinite(x).all()
        or not np.isfinite(target).all()
        or epochs < 1
    ):
        raise ValueError("expected aligned finite training trajectories")
    # Bootstrap whole experiments so samples in the same discharge stay together.
    idx = np.random.default_rng(seed).integers(len(x), size=len(x))
    center = x.mean((0, 1), dtype=float)
    scale = x.std((0, 1), dtype=float).clip(1e-8)
    output_scale = np.sqrt(np.mean(target.astype(float) ** 2, axis=(0, 1))).clip(1e-6)
    inputs = torch.tensor((x[idx] - center) / scale, dtype=torch.float32, device=device).flatten(
        0, 1
    )
    labels = torch.tensor(target[idx] / output_scale, dtype=torch.float32, device=device).flatten(
        0, 1
    )
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(13, WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, target.shape[-1]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        errors = (model(inputs) - labels).square()
        loss = errors.mean()
        if target.shape[-1] == 101:
            loss = errors[:, 0].mean() + 0.25 * errors[:, 1:].mean()
        loss.backward()
        optimizer.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    # Fold normalization into the first and last affine layers for PyBaMM and NumPy.
    w, b, v, c, u, d = [p.detach().cpu().numpy().astype(float) for p in model.parameters()]
    return dict(
        w=w / scale,
        b=b - (w / scale) @ center,
        v=v,
        c=c,
        u=u * output_scale[:, None],
        d=d * output_scale,
    )
