"""Single-model loss balancing and pre-projection diagnostics, portable to Colab.

Use one Balancer per model and one scalar per objective. The supplied weights
convert each loss to a comparable scale before adaptation. A zero weight disables
an objective for the entire run. Diagnostics always refer to the raw gradients
over the supplied parameters, including both real and imaginary components.
"""

import math
from collections.abc import Iterable
from random import Random

import torch
from torch import Tensor, nn

METHODS = ("fixed", "gradnorm", "annealing", "relobralo", "curriculum", "pcgrad")


def _flat(value: Tensor) -> Tensor:
    return (torch.view_as_real(value.resolve_conj()) if value.is_complex() else value).flatten()


def _gradients(terms: list[Tensor], params: list[nn.Parameter]) -> Tensor:
    rows = []
    for i, term in enumerate(terms):
        grads = torch.autograd.grad(
            term, params, allow_unused=True, retain_graph=i + 1 < len(terms)
        )
        if all(grad is None for grad in grads):
            raise ValueError("an objective is disconnected from all trainable parameters")
        rows.append(
            torch.cat(
                [
                    _flat(grad if grad is not None else torch.zeros_like(p))
                    for p, grad in zip(params, grads, strict=True)
                ]
            )
        )
    return torch.stack(rows)


def _install(update: Tensor, params: list[nn.Parameter]) -> None:
    sizes = [p.numel() * (2 if p.is_complex() else 1) for p in params]
    for p, piece in zip(params, update.split(sizes), strict=True):
        if p.is_complex():
            # Clone so an odd offset from a preceding real parameter is valid.
            piece = torch.view_as_complex(piece.to(p.real.dtype).clone().reshape(-1, 2))
        p.grad = piece.to(p.dtype).reshape_as(p)


def _ratios(values: Tensor, baseline: Tensor) -> Tensor:
    # A constraint that starts exactly satisfied has no well-defined relative rate.
    return torch.where(baseline > 0, values / baseline, 1.0).clamp_max(1e6)


def _project(rows: Tensor, rng: Random) -> Tensor:
    """PCGrad (Yu et al., Algorithm 1). Project against original directions."""
    projected = rows.clone()
    norms = rows.norm(dim=1, keepdim=True)
    unit = rows / torch.where(norms > 0, norms, 1.0)
    order = []
    for i in range(len(rows)):
        others = [j for j in range(len(rows)) if j != i]
        rng.shuffle(others)
        order.append(others)
    for indices in torch.tensor(order, dtype=torch.long, device=rows.device).T:
        directions = unit[indices]
        dot = (projected * directions).sum(1, keepdim=True)
        projected -= dot.clamp_max(0) * directions
    return projected.sum(0)


class Balancer:
    """Apply one loss policy, preserving the caller's model optimizer and learning rate."""

    def __init__(
        self,
        method: str,
        weights: dict[str, float],
        physics: tuple[str, ...],
        steps: int,
        seed: int = 0,
    ) -> None:
        if method not in METHODS or type(steps) is not int or steps < 1:
            raise ValueError("unknown balancing method or invalid step count")
        if not weights or not all(isinstance(k, str) and k for k in weights):
            raise ValueError("supply named objective weights")
        if any(not math.isfinite(w) or w < 0 for w in weights.values()) or not any(
            weights.values()
        ):
            raise ValueError("weights must be finite and nonnegative with at least one positive")
        if not set(physics).issubset(weights):
            raise ValueError("unknown physics objective")
        self.method = method
        self.names = tuple(weights)
        self.base = tuple(weights.values())
        self.physics = tuple(k in physics for k in weights)
        self.active = [i for i, weight in enumerate(self.base) if weight]
        self.anchor = next((self.names.index(k) for k in physics if weights[k]), self.active[0])
        self.steps = steps
        self.index = 0
        self.rng = Random(seed)

    def _weights(self, values: Tensor, base: Tensor, gradients: Tensor | None) -> Tensor:
        if self.method in ("fixed", "pcgrad") or len(self.active) == 1:
            return base
        if self.method == "curriculum":
            if not any(self.physics[i] for i in self.active):
                return base
            fraction = min(1.0, self.index / max(1, self.steps // 2))
            return base * base.new_tensor([1.0 if p else fraction for p in self.physics])
        if self.index == 0:
            self.factor = torch.ones_like(base)
            self.initial = self.previous = values
        if self.method == "annealing":
            # Wang et al. Keep the first physics term fixed. Smooth the ratio
            # of its largest derivative to each other term's mean magnitude.
            assert gradients is not None
            magnitude = gradients.abs() * base[:, None]
            peak = magnitude[self.anchor].max()
            means = magnitude.mean(1)
            target = torch.where((peak > 0) & (means > 0), peak / means, self.factor)
            self.factor = self.factor.lerp(target.clamp_max(1e6), 0.1)
            self.factor[self.anchor] = 1
            return base * self.factor
        rates = _ratios(values, self.initial)[self.active]
        self.initial = torch.where(self.initial > 0, self.initial, values)
        if self.method == "relobralo":
            # Bischof & Kraus, Eq. 11. T=1, alpha=0.9, E[rho]=0.99.
            if self.index:
                history = self.factor[self.active]
                if self.rng.random() < 0.01:
                    history = len(self.active) * rates.softmax(0)
                recent = _ratios(values, self.previous)[self.active]
                self.factor[self.active] = history.lerp(len(self.active) * recent.softmax(0), 0.1)
            self.previous = values
            return base * self.factor
        # GradNorm (Chen et al., Algorithm 1) with alpha=1.5. At positive
        # multipliers the exact L1 derivative with frozen targets is sign(G-T)
        # times the base norm. Scale the SGD step to move at most 0.025.
        assert gradients is not None
        applied = base * self.factor
        norms = (base * gradients.norm(dim=1))[self.active]
        factors = self.factor[self.active]
        actual = factors * norms
        target = actual.mean() * (rates / rates.mean().clamp_min(1e-12)).pow(1.5)
        derivative = (actual - target).sign() * norms
        updated = (factors - 0.025 * derivative / norms.max().clamp_min(1e-12)).clamp_min(1e-6)
        self.factor[self.active] = updated / updated.mean()
        return applied

    def backward(
        self,
        losses: dict[str, Tensor],
        parameters: Iterable[nn.Parameter],
        step: int,
        *,
        record: bool = True,
    ) -> dict[str, object]:
        """Set parameter gradients. Call after zero_grad and before optimizer.step.

        Steps are consecutive and zero-based. The reported weighted loss precedes
        PCGrad projection. A zero gradient has no direction, so its cosines are null.
        """
        if step != self.index or step >= self.steps or type(step) is not int:
            raise ValueError("expected the next zero-based training step")
        if losses.keys() != set(self.names):
            raise ValueError("objective names must match the configured weights")
        params = [p for p in parameters if p.requires_grad]
        if not params or len(set(params)) != len(params):
            raise ValueError("supply unique trainable parameters")
        terms = [losses[name] for name in self.names]
        if any(t.ndim or not t.is_floating_point() or not t.requires_grad for t in terms):
            raise ValueError("supply differentiable real scalar losses")
        stacked = torch.stack(terms)
        values = stacked.detach()
        base = values.new_tensor(self.base)
        if not (torch.isfinite(values) & (values >= 0) & torch.isfinite(base)).all():
            raise ValueError("expected finite nonnegative losses and representable weights")
        if self.method in ("gradnorm", "annealing", "pcgrad"):
            gradients = _gradients(terms, params)
            if not torch.isfinite(gradients.norm(dim=1)).all():
                raise FloatingPointError("nonfinite objective gradient")
            weights = self._weights(values, base, gradients)
            if self.method == "pcgrad":
                update = _project((gradients * weights[:, None])[self.active], self.rng)
            else:
                update = weights.to(gradients.dtype) @ gradients
        else:
            # Different reduction orders can change Adam trajectories. Always
            # differentiate the same scalar, even on diagnostic sampling steps.
            weights = self._weights(values, base, None)
            rows = _gradients([*(terms if record else []), weights @ stacked], params)
            gradients, update = rows[:-1], rows[-1]
        total = weights @ values
        if not (torch.isfinite(total) & torch.isfinite(update.norm())):
            raise FloatingPointError("nonfinite weighted loss or gradient")
        _install(update, params)
        self.index += 1
        if not record:
            return {}

        norms = gradients.norm(dim=1)
        if not torch.isfinite(norms).all():
            raise FloatingPointError("nonfinite objective gradient")
        unit = gradients / torch.where(norms > 0, norms, 1.0)[:, None]
        similarities = (unit @ unit.T).clamp(-1, 1).tolist()
        lengths = norms.tolist()
        cosines = {
            name: {
                other: similarities[i][j] if lengths[i] and lengths[j] else None
                for j, other in enumerate(self.names)
            }
            for i, name in enumerate(self.names)
        }
        active = [i for i, w in enumerate(weights.tolist()) if w]
        return {
            "step": step,
            "losses": dict(zip(self.names, values.tolist(), strict=True)),
            "weights": dict(zip(self.names, weights.tolist(), strict=True)),
            "norms": dict(zip(self.names, lengths, strict=True)),
            "cosines": cosines,
            "weighted_loss": total.item(),
            "update_norm": update.norm().item(),
            "conflicts": sum(similarities[i][j] < 0 for i in active for j in active if i < j),
        }
