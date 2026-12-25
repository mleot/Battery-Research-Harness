"""Individual particle operators with separate diffusion, surface and inventory losses."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from battery.ml.balancing import METHODS, Balancer
from battery.ml.particle_checkpoint import Chunk, capture, restore
from battery.ml.particle_training import Operators, Training, collocation, residuals


@dataclass(frozen=True)
class Trial:
    method: str = "fixed"
    steps: int = 100
    labels: int = 10
    points: int = 128
    width: int = 32
    time_std: float = 10.0
    seed: int = 41
    record_every: int = 10
    pde_weight: float = 0.1
    boundary_weight: float = 1.0
    data_weight: float = 1.0
    inventory_weight: float = 0.0

    def __post_init__(self) -> None:
        sizes = (self.steps, self.labels, self.points, self.width, self.record_every)
        if any(type(v) is not int or v < 1 for v in sizes):
            raise ValueError("positive integer dimensions required")
        if type(self.seed) is not int or self.seed < 0 or self.method not in METHODS:
            raise ValueError("invalid balancing method or seed")
        if not np.isfinite(self.time_std) or self.time_std <= 0:
            raise ValueError("temporal scale must be positive and finite")
        weights = list(self.weights().values())
        if not weights or not np.isfinite(weights).all() or min(weights) < 0:
            raise ValueError("use nonnegative weights and at least one active loss")
        if self.method == "curriculum" and (
            self.steps < 2 or not self.data_weight or len(weights) < 2
        ):
            raise ValueError("a curriculum needs both sources and at least two updates")

    def weights(self) -> dict[str, float]:
        weights = dict(
            pde=self.pde_weight,
            boundary=self.boundary_weight,
            inventory=self.inventory_weight,
            data=self.data_weight,
        )
        return {k: v for k, v in weights.items() if v}


class _SingleArm(Training):
    """Use the original batched DeepONet with a single parameter block."""

    def arms(self) -> list[tuple[str, int, float]]:
        return [("hybrid", self.counts[0], self.weights[0])]


def inventory_error(field: Tensor, current_a: Tensor, alpha: float, beta: float) -> Tensor:
    """Dimensionless inventory mismatch on the original 21-radius, 601-time grid.

    Spherical diffusion with a charging-positive gradient beta * I at the surface
    gives d<field>/dt = 3 alpha beta I in normalized time. The volume factor 3
    cancels the 1/3 in Simpson's rule. Current is piecewise linear.
    """
    if field.shape != (len(current_a), 21, 601) or current_a.shape != (len(field), 601):
        raise ValueError("expected [batch, 21, 601] fields and [batch, 601] currents")
    radius = torch.linspace(0, 1, 21, dtype=field.dtype, device=field.device)
    weights = field.new_tensor([1, *([4, 2] * 9), 4, 1]) * radius.square() / 20
    charge = torch.cumulative_trapezoid(current_a, dx=1 / 600, dim=-1)
    return weights @ field - 3 * alpha * beta * torch.nn.functional.pad(charge, (1, 0))


def fit(
    spec: Trial,
    virtual: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    constants: tuple[float, float],
    device: str = "cpu",
    *,
    chunk: Chunk | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Train on requested sources only. Use independent draw streams across sources."""
    weights = spec.weights()
    physics = tuple(k for k in weights if k != "data")
    policy = Balancer(spec.method, weights, physics, spec.steps, spec.seed)
    generators = {}
    if physics:
        if virtual.shape != (len(virtual), 601) or len(virtual) < 4:
            raise ValueError("need at least four virtual profiles with 601 time samples")
        if len(constants) != 2 or not np.isfinite(constants).all() or min(constants) <= 0:
            raise ValueError("positive finite diffusivity and surface coefficient required")
        pool = torch.as_tensor(virtual, dtype=torch.float32, device=device)
        if not pool.isfinite().all() or pool[:, 0].any():
            raise ValueError("virtual currents must be finite and begin at rest")
        generators["forcing"] = torch.Generator(device=device).manual_seed(spec.seed + 1000)
        r, t = collocation(spec.points, device)
    if "data" in weights:
        if len(x) < spec.labels or x.shape != (len(x), 601) or y.shape != (len(x), 21, 601):
            raise ValueError("insufficient or misaligned labeled trajectories")
        profiles = torch.as_tensor(x[: spec.labels], dtype=torch.float32, device=device)
        targets = torch.as_tensor(y[: spec.labels], dtype=torch.float32, device=device)
        if not profiles.isfinite().all() or profiles[:, 0].any() or not targets.isfinite().all():
            raise ValueError("expected finite training data and a rested start")
        generators["data"] = torch.Generator(device=device).manual_seed(spec.seed + 2000)
    layout = _SingleArm(
        spec.steps,
        spec.points,
        spec.width,
        spec.time_std,
        counts=(spec.labels,),
        seeds=(spec.seed,),
    )
    model = Operators(layout).to(device)
    radii = torch.linspace(0, 1, 21, device=device)[:, None]
    times = torch.linspace(0, 1, 601, device=device)[:, None]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    elapsed = 0.0
    if chunk and chunk.previous:
        previous = chunk.previous
        if not 0 < previous.completed <= spec.steps:
            raise ValueError("invalid checkpoint step")
        restore(previous, model, optimizer, policy, generators)
        history = previous.history.copy()
        elapsed = previous.elapsed_s
    end = min(spec.steps, policy.index + chunk.max_steps) if chunk else spec.steps
    start = perf_counter()
    for step in range(policy.index, end):
        lr = 0.001 * 0.8 ** (step * 10 // spec.steps)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        if physics:
            draws = torch.randint(len(pool), (4,), generator=generators["forcing"], device=device)
            currents = pool[draws]
            if "pde" in weights or "boundary" in weights:
                pde, surface = residuals(model, currents, r, t, *constants)
                if "pde" in weights:
                    losses["pde"] = pde.square().mean()
                if "boundary" in weights:
                    losses["boundary"] = surface.square().mean()
            if "inventory" in weights:
                field = model.field(currents, radii, times)[0]
                losses["inventory"] = inventory_error(field, currents, *constants).square().mean()
        if "data" in weights:
            # Match the paper's adaptive batch size, using all labels through ten.
            if spec.labels <= 10:
                xb, yb = profiles, targets
            else:
                idx = torch.randint(
                    spec.labels, (spec.labels // 10,), generator=generators["data"], device=device
                )
                xb, yb = profiles[idx], targets[idx]
            losses["data"] = (model.field(xb, radii, times)[0] - yb).square().mean()
        record = step % spec.record_every == 0 or step == spec.steps - 1
        row = policy.backward(losses, model.parameters(), step, record=record)
        optimizer.step()
        if record:
            history.append(dict(**row, lr=lr, elapsed_s=elapsed + (perf_counter() - start)))
        if chunk and ((step + 1) % chunk.every == 0 or step + 1 == end):
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed += perf_counter() - start
            chunk.save(capture(model, optimizer, policy, generators, elapsed, history))
            start = perf_counter()
    arrays = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("nonfinite learned particle weights")
    details = dict(
        history=history,
        elapsed_s=elapsed if chunk else perf_counter() - start,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    if chunk:
        details["completed_steps"] = policy.index
    return arrays, details


def score(
    arrays: dict[str, np.ndarray], initial: float, test: dict[str, np.ndarray], scale: int
) -> dict:
    """Mean raw surface NMAPE on independent Gaussian and application profiles."""
    from battery.ml.particle import application_currents, operator_field, surface_nmapes

    groups = {}
    validation = f"id{scale}"
    for name in (validation, *application_currents()):
        prediction = operator_field(arrays, initial, test[name], np.array([1.0]))[0, :, 0]
        errors = surface_nmapes(prediction, test[name + "_field"][:, -1])
        groups[name] = float(errors.mean())
    id_error = groups.pop(validation)
    return dict(
        validation=id_error, application=float(np.mean(list(groups.values()))), groups=groups
    )
