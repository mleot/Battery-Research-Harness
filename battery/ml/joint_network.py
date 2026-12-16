"""Two-head SPMe correction with an optional inverse-sensitive voltage loss."""

import numpy as np
import torch
from torch import Tensor, nn

if __package__:
    from battery.ml.state_network import EPOCHS, StateResidual
else:
    from state_network import EPOCHS, StateResidual

ARMS = ("voltage", "sensitivity", "spatial", "joint")
DAMPING_V = 0.0025
SHIFT_WEIGHT_MV = 3.0
FIELD_WEIGHT_MV = 0.1


def inverse_map(jacobian_v: np.ndarray) -> np.ndarray:
    """Damped local least-squares map from mV errors to log-coordinate shifts."""
    if jacobian_v.ndim != 3 or jacobian_v.shape[-1] != 4 or not np.isfinite(jacobian_v).all():
        raise ValueError("expected finite trajectory by time by four sensitivities")
    u, s, vt = np.linalg.svd(jacobian_v, full_matrices=False)
    factors = 0.001 * s / (s * s + DAMPING_V**2)
    return (vt.swapaxes(1, 2) * factors[:, None, :]) @ u.swapaxes(1, 2)


class JointResidual(StateResidual):
    """Voltage forward path stays compatible with the existing inverse solver."""

    def __init__(self, arm: str) -> None:
        if arm not in ARMS:
            raise ValueError("unknown joint training arm")
        super().__init__(states=True)
        self.arm = arm
        self.field_head = nn.Linear(64, 100)
        self.register_buffer("field_scale", torch.ones(5, 1))

    def heads(self, x: Tensor) -> tuple[Tensor, Tensor]:
        shared = self.layers[:-1]((x - self.center) / self.scale)
        return self.layers[-1](shared).squeeze(-1), self.field_head(shared).unflatten(-1, (5, 20))

    def reconstruct(self, x: Tensor, spme_mol_m3: Tensor) -> Tensor:
        if self.arm not in ("joint", "spatial"):
            raise ValueError("no supervised field head")
        if spme_mol_m3.shape != (*x.shape[:-1], 5, 20):
            raise ValueError("expected matched through-thickness profiles")
        return spme_mol_m3 + self.heads(x)[1] * self.field_scale


def train_joint(
    x: np.ndarray,
    target_v: np.ndarray,
    high_j: np.ndarray,
    delta_mol_m3: np.ndarray,
    *,
    arm: str,
    seed: int,
    device: str,
    epochs: int = EPOCHS,
) -> JointResidual:
    if (
        x.ndim != 3
        or x.shape[2] != 18
        or x.shape[:2] != target_v.shape
        or not target_v.size
        or high_j.shape != (*target_v.shape, 4)
        or delta_mol_m3.shape != (*target_v.shape, 5, 20)
        or not all(np.isfinite(a).all() for a in (x, target_v, high_j, delta_mol_m3))
        or epochs < 1
    ):
        raise ValueError("require finite, aligned joint training arrays")
    torch.manual_seed(seed)
    model = JointResidual(arm).to(device)

    def tensor(a: np.ndarray) -> Tensor:
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    inputs = tensor(x)
    model.center.copy_(inputs.mean((0, 1)))
    model.scale.copy_(inputs.std((0, 1), correction=0).clamp_min(1e-6))
    target_mv = tensor(1000 * (target_v - x[..., 11]))
    projection = tensor(inverse_map(high_j)) if arm in ("sensitivity", "joint") else None
    normalized = None
    if arm in ("spatial", "joint"):
        fields = tensor(delta_mol_m3)
        model.field_scale.copy_(fields.square().mean((0, 1, 3)).sqrt().clamp_min(1e-6)[:, None])
        normalized = fields / model.field_scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        voltage, profiles = model.heads(inputs)
        error_mv = target_mv - voltage
        loss = error_mv.square().mean()
        if projection is not None:
            shift = projection @ error_mv.unsqueeze(-1)
            loss = loss + SHIFT_WEIGHT_MV**2 * shift.square().mean()
        if normalized is not None:
            loss = loss + FIELD_WEIGHT_MV**2 * (profiles - normalized).square().mean()
        loss.backward()
        optimizer.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite joint loss")
    return model.cpu().eval()
