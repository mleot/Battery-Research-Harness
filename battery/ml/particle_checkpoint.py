"""Numerical state between completed Adam updates of one particle operator."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from battery.ml.balancing import Balancer
from battery.ml.particle_training import Operators


@dataclass(frozen=True)
class Snapshot:
    completed: int
    elapsed_s: float
    history: list[dict]
    tensors: dict[str, np.ndarray]


@dataclass(frozen=True)
class Chunk:
    """Run at most max_steps new updates on the original full-length schedule."""

    max_steps: int
    save: Callable[[Snapshot], None]
    previous: Snapshot | None = None
    every: int = 500

    def __post_init__(self) -> None:
        if any(type(i) is not int or i < 1 for i in (self.max_steps, self.every)):
            raise ValueError("positive integer chunk and checkpoint intervals required")


def _adaptive(policy: Balancer) -> tuple[str, ...]:
    if len(policy.active) > 1 and policy.method in ("gradnorm", "annealing", "relobralo"):
        return ("initial", "previous", "factor")
    return ()


def capture(
    model: Operators,
    adam: torch.optim.Adam,
    policy: Balancer,
    generators: dict[str, torch.Generator],
    elapsed_s: float,
    history: list[dict],
) -> Snapshot:
    """Snapshot after optimizer.step. Gradients are cleared before the next update."""
    tensors = {f"model.{k}": t for k, t in model.state_dict().items()}
    for name, parameter in model.named_parameters():
        for key, value in adam.state[parameter].items():
            tensors[f"adam.{name}.{key}"] = value
    for key in _adaptive(policy):
        tensors[f"policy.{key}"] = getattr(policy, key)
    for key, generator in generators.items():
        tensors[f"rng.{key}"] = generator.get_state()
    # PCGrad and ReLoBRaLo only draw from shuffle/random, never the Gaussian cache.
    tensors["rng.policy"] = torch.tensor(policy.rng.getstate()[1], dtype=torch.int64)
    arrays = {k: t.detach().cpu().numpy().copy() for k, t in tensors.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("nonfinite training state")
    return Snapshot(policy.index, elapsed_s, history.copy(), arrays)


def restore(
    snapshot: Snapshot,
    model: Operators,
    adam: torch.optim.Adam,
    policy: Balancer,
    generators: dict[str, torch.Generator],
) -> None:
    """Restore into fresh objects built with the same trial, data and runtime."""
    remaining = snapshot.tensors.copy()

    def take(name: str, template: Tensor) -> Tensor:
        a = remaining.pop(name, None)
        if (
            a is None
            or a.shape != tuple(template.shape)
            or a.dtype != template.cpu().numpy().dtype
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"invalid checkpoint tensor {name}")
        return torch.tensor(a, device=template.device)

    model.load_state_dict({k: take(f"model.{k}", t) for k, t in model.state_dict().items()})
    for name, parameter in model.named_parameters():
        # Default non-capturable Adam keeps its step on CPU, even on CUDA.
        state = adam.state[parameter]
        prefix = f"adam.{name}."
        state["step"] = take(prefix + "step", torch.zeros(()))
        if state["step"].item() != snapshot.completed:
            raise ValueError("inconsistent Adam update count")
        for key in ("exp_avg", "exp_avg_sq"):
            state[key] = take(prefix + key, parameter.detach())
    for key in _adaptive(policy):
        template = model.branch.new_empty(len(policy.names))
        setattr(policy, key, take(f"policy.{key}", template))
    for key, generator in generators.items():
        generator.set_state(take(f"rng.{key}", generator.get_state()))
    version, state, _ = policy.rng.getstate()
    rng = take("rng.policy", torch.tensor(state, dtype=torch.int64))
    policy.rng.setstate((version, tuple(rng.tolist()), None))
    policy.index = snapshot.completed
    if remaining:
        raise ValueError("unexpected checkpoint tensors")
