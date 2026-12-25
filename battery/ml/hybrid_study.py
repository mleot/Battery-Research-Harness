"""Paired, single-model experiments. This module can run unchanged in a Colab VM."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

if __package__:
    from battery.ml.balancing import METHODS, Balancer
    from battery.ml.operator_zoo import ARCHITECTURES, EXTRA_OBJECTIVES, build_model, objectives
else:
    from balancing import METHODS, Balancer
    from operator_zoo import ARCHITECTURES, EXTRA_OBJECTIVES, build_model, objectives


@dataclass(frozen=True)
class Trial:
    architecture: str = "deeponet"
    method: str = "fixed"
    mode: str = "hybrid"
    seed: int = 113
    steps: int = 200
    width: int = 48
    labels: int = 8
    virtual: int = 128
    batch_size: int = 4
    record_every: int = 10
    learning_rate: float = 0.004
    pde: float = 10.0
    salt: float = 1.0
    voltage: float = 1.0
    flux: float = 0.0
    voltage_slope: float = 0.0

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES or self.method not in METHODS:
            raise ValueError("unknown architecture or balancing method")
        if self.mode not in ("data", "physics", "hybrid"):
            raise ValueError("unknown supervision mode")
        if self.mode != "hybrid" and self.method != "fixed":
            raise ValueError("use fixed weights for the single-source controls")
        sizes = (
            self.steps,
            self.width,
            self.labels,
            self.virtual,
            self.batch_size,
            self.record_every,
        )
        if (
            any(type(n) is not int or n < 1 for n in sizes)
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError("expected positive integer dimensions and nonnegative seed")
        if self.method == "curriculum" and self.steps < 2:
            raise ValueError("a curriculum needs at least two updates")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")
        weights = (self.pde, self.salt, self.voltage, self.flux, self.voltage_slope)
        if not np.isfinite(weights).all() or min(weights) < 0:
            raise ValueError("invalid objective weight")
        if (self.mode != "data" and not self.pde) or (
            self.mode != "physics" and not any(weights[1:])
        ):
            raise ValueError("supervision mode requires a positive weight for each source")

    def weights(self) -> dict[str, float]:
        result = {} if self.mode == "data" else {"pde": self.pde}
        if self.mode != "physics":
            result.update(salt=self.salt, voltage=self.voltage)
            result.update({k: getattr(self, k) for k in EXTRA_OBJECTIVES if getattr(self, k)})
        return result


def fit(arrays: dict[str, np.ndarray], spec: Trial, device: str) -> tuple[nn.Module, dict]:
    """Train from the supplied training split. Never transfer held-out inputs or labels."""
    labeled = spec.mode != "physics"
    physical = spec.mode != "data"
    keys = ["mass"]
    if physical:
        if len(arrays["virtual_x"]) < spec.virtual:
            raise ValueError("insufficient virtual forcing")
        keys.extend(("virtual_x", "virtual_z", "step", "start", "end", "left"))
    if labeled:
        if len(arrays["x"]) < spec.labels:
            raise ValueError("insufficient training labels")
        keys.extend(("x", "z", "salt", "gradient", "base", "voltage"))
        if spec.flux and not physical:
            keys.append("left")
    batch = {key: torch.as_tensor(arrays[key], dtype=torch.float32, device=device) for key in keys}
    step = torch.as_tensor(arrays["step"]) if spec.architecture == "coupled_ode" else None
    model = build_model(spec.architecture, spec.width, spec.seed, step=step).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.learning_rate)
    weights = spec.weights()
    extras = tuple(k for k in EXTRA_OBJECTIVES if k in weights)
    policy = Balancer(spec.method, weights, ("pde",) if physical else (), spec.steps, spec.seed)

    # Separate streams keep the labeled indices identical to the data control.
    def draws(size: int, enabled: bool, offset: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(spec.seed + offset)
        return torch.randint(size, (spec.steps, spec.batch_size if enabled else 0), generator=g).to(
            device
        )

    labels = draws(spec.labels, labeled, 1000)
    virtual = draws(spec.virtual, physical, 2000)
    history = []
    start = perf_counter()
    for i in range(spec.steps):
        lr = spec.learning_rate * 0.7 ** (i * 10 // spec.steps)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        terms = objectives(model, batch, labels[i], virtual[i], extras)
        record = i % spec.record_every == 0 or i == spec.steps - 1
        diagnostics = policy.backward(terms, model.parameters(), i, record=record)
        optimizer.step()
        if record:
            history.append(dict(**diagnostics, lr=lr, elapsed_s=perf_counter() - start))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("nonfinite learned parameters")
    return model.eval(), dict(
        history=history,
        elapsed_s=perf_counter() - start,
        parameters=sum(p.numel() for p in model.parameters()),
        labels_seen=int(labels.unique().numel()),
        virtual_seen=int(virtual.unique().numel()),
    )


def restore(spec: Trial, arrays: dict[str, np.ndarray]) -> nn.Module:
    """Rebuild a CPU model from tensor arrays without loading pickled Python objects."""
    step = None
    if spec.architecture == "coupled_ode":
        if "operator.step" not in arrays:
            raise ValueError("missing physical diffusion step")
        step = torch.from_numpy(arrays["operator.step"])
    model = build_model(spec.architecture, spec.width, spec.seed, step=step)
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("nonfinite model state")
    model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)
    return model.eval()
