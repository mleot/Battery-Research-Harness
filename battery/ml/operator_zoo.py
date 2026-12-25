"""Interchangeable causal corrections for the 60-volume Chen2020 SPMe salt model.

Inputs are the 36 features of spme_dynamics.history on the 5 s grid. Every
architecture receives the same current-driven linear solution and returns an
additive salt correction in mol/L. The nonlinear voltage readout remains external.
"""

import math

import torch
from torch import Tensor, nn

if __package__:
    from battery.ml.spme_training import remainder, residual
else:
    # Colab receives this module and the residual implementation side by side.
    from spme_training import remainder, residual

ORIGINAL = ("deeponet", "nonlinear", "fno", "recurrent", "neural_ode")
ARCHITECTURES = ORIGINAL + ("linear", "reduced", "coupled_ode")
EXTRA_OBJECTIVES = ("flux", "voltage_slope")
DT_S = 5.0


class _Branch(nn.Module):
    """The original SPMe branch or its deeper variant, both with a learned grid trunk."""

    def __init__(self, width: int, deep: bool) -> None:
        super().__init__()
        self.branch = nn.Parameter(torch.randn(36, width) / 6)
        self.hidden = nn.Linear(width, width, bias=False) if deep else None
        self.trunk = nn.Parameter(torch.zeros(width, 60))

    def forward(self, x: Tensor) -> Tensor:
        h = (x @ self.branch).tanh()
        if self.hidden is not None:
            h = self.hidden(h).tanh()
        return h @ self.trunk


class _Reduced(nn.Module):
    """Nonlinear amplitudes of at most eight nonconstant reflected spatial modes."""

    def __init__(self, width: int) -> None:
        super().__init__()
        rank = min(width, 8)
        phases = (torch.arange(60)[:, None] + 0.5) * torch.arange(1, rank + 1) * (math.pi / 60)
        self.register_buffer("modes", phases.cos().T)
        self.encode = nn.Linear(36, width, bias=False)
        self.amplitude = nn.Linear(width, rank, bias=False)
        nn.init.zeros_(self.amplitude.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.amplitude(self.encode(x).tanh()) @ self.modes


class _Coupled(nn.Module):
    """A learned source inside the physical salt-error dynamics, with state feedback."""

    def __init__(self, width: int, step: Tensor) -> None:
        super().__init__()
        if (
            step.shape != (60, 60)
            or not step.isfinite().all()
            or step.min() < -1e-6
            or not torch.allclose(step.sum(1), torch.ones_like(step[:, 0]), atol=1e-5)
        ):
            raise ValueError("expected a 60-node diffusion propagator with unit row sums")
        self.register_buffer("step", step.detach().to(dtype=torch.float32).clone())
        self.forcing = nn.Linear(36, width, bias=False)
        self.feedback = nn.Linear(60, width, bias=False)
        self.source = nn.Linear(width, 60, bias=False)
        nn.init.zeros_(self.source.weight)

    def forward(self, x: Tensor, mass: Tensor) -> Tensor:
        # Lie splitting. Propagate the previous correction with exp(A dt), then
        # integrate a bounded neural source for one step and project the inventory.
        if not torch.allclose(mass @ self.step, mass, atol=1e-6, rtol=1e-5):
            raise ValueError("diffusion propagator does not conserve this pore inventory")
        state = x.new_zeros((len(x), 60))
        states = [state]
        drive = self.forcing(x)
        for knot in drive[:, 1:].unbind(1):
            diffused = state @ self.step.T
            rate = self.source((knot + self.feedback(diffused)).tanh()).tanh()
            state = diffused + (DT_S / 10.0) * rate
            state = state - (state @ mass).unsqueeze(-1)
            states.append(state)
        return torch.stack(states, dim=1)


class _SpatialFourier(nn.Module):
    """One Fourier layer on the reflected cell-index grid, with a local skip.

    A real cosine basis implements an even spectral kernel without wrapping the
    two electrodes together. Only the spatial coordinate is transformed. The
    physical geometry still enters the mass projection and finite-volume loss.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        # Six groups (two powers times three memory scales), each with these probes.
        probes = torch.tensor([0, 10, 19, 40, 49, 59])
        cells = torch.arange(60)
        right = torch.searchsorted(probes, cells).clamp_min(1)
        fraction = (cells - probes[right - 1]) / (probes[right] - probes[right - 1])
        eye = torch.eye(6)
        sampling = torch.lerp(eye[right - 1], eye[right], fraction[:, None])
        self.register_buffer("interpolate", sampling.T)
        modes = 12
        phase = math.pi * (cells[:, None] + 0.5) * torch.arange(modes) / 60
        basis = phase.cos() * math.sqrt(2 / 60)
        basis[:, 0] = 1 / math.sqrt(60)
        self.register_buffer("basis", basis)
        self.lift = nn.Linear(6, width, bias=False)
        self.kernel = nn.Parameter(torch.randn(modes, width, width) / math.sqrt(width))
        self.local = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x: Tensor) -> Tensor:
        features = (x.unflatten(-1, (6, 6)) @ self.interpolate).transpose(-1, -2)
        h = self.lift(features)
        modes = self.basis.T @ h
        mixed = torch.einsum("btmi,mij->btmj", modes, self.kernel)
        return self.readout((self.local(h) + self.basis @ mixed).tanh()).squeeze(-1)


class _LatentDynamics(nn.Module):
    """GRU or a driven latent ODE coupled one-way to the linear SPMe states."""

    def __init__(self, width: int, ode: bool) -> None:
        super().__init__()
        if ode:
            self.forcing = nn.Linear(36, width, bias=False)
            self.feedback = nn.Parameter(torch.randn(width, width) / math.sqrt(width))
            self.logit = nn.Parameter(torch.zeros(width))
            self.gru = None
        else:
            self.gru = nn.GRU(36, width, batch_first=True, bias=False)
        self.readout = nn.Linear(width, 60, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, x: Tensor) -> Tensor:
        if self.gru is not None:
            return self.readout(self.gru(x)[0])
        # dh/dt = (tanh(W h + forcing) - h) / tau, tau in [5, 30] seconds.
        # Bound the recurrent gain and use explicit midpoint on the SPMe grid.
        gain = self.feedback / self.feedback.norm().clamp_min(1)
        step = DT_S / (5 + 25 * self.logit.sigmoid())
        drive = self.forcing(x).unbind(1)
        h = torch.zeros_like(drive[0])
        states = [h]
        for start, end in zip(drive[:-1], drive[1:], strict=True):
            mid = h + 0.5 * step * ((h @ gain + start).tanh() - h)
            h = h + step * ((mid @ gain + (start + end) * 0.5).tanh() - mid)
            states.append(h)
        return self.readout(torch.stack(states, dim=1))


class _Conservative(nn.Module):
    def __init__(self, operator: nn.Module) -> None:
        super().__init__()
        self.operator = operator

    def forward(self, x: Tensor, mass: Tensor) -> Tensor:
        if x.ndim != 3 or not x.shape[1] or x.shape[-1] != 36 or mass.shape != (60,):
            raise ValueError("expected [batch, time, 36] histories and 60 pore-volume weights")
        # Start at equilibrium and remove the pore-volume mean at every time.
        if isinstance(self.operator, _Coupled):
            return 0.04 * self.operator(x, mass / mass.sum())
        raw = 0.04 * self.operator(x)
        delta = raw - (raw @ (mass / mass.sum())).unsqueeze(-1)
        return nn.functional.pad(delta[:, 1:], (0, 0, 1, 0))


def build_model(
    architecture: str, width: int, seed: int, *, step: Tensor | None = None
) -> nn.Module:
    """Construct on CPU without changing the caller's random number stream."""
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unsupported architecture: {architecture}")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("width must be a positive integer")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if architecture == "linear":
            operator = nn.Sequential(
                nn.Linear(36, width, bias=False), nn.Linear(width, 60, bias=False)
            )
            nn.init.zeros_(operator[1].weight)
        elif architecture == "reduced":
            operator = _Reduced(width)
        elif architecture == "coupled_ode":
            if step is None:
                raise ValueError("coupled_ode requires the physical 5 s diffusion step")
            operator = _Coupled(width, step)
        elif architecture == "fno":
            operator = _SpatialFourier(width)
        elif architecture in ("neural_ode", "recurrent"):
            operator = _LatentDynamics(width, ode=architecture == "neural_ode")
        else:
            operator = _Branch(width, deep=architecture == "nonlinear")
    return _Conservative(operator)


def _flux(salt: Tensor, left: Tensor) -> Tensor:
    """Left-to-right diffusive flux divided by nominal face conductance, in mol/L."""
    return -(salt + remainder(salt, left)).diff(dim=-1)


def objectives(
    model: nn.Module,
    batch: dict[str, Tensor],
    idx: Tensor,
    virtual: Tensor,
    extras: tuple[str, ...] = (),
) -> dict[str, Tensor]:
    """Return unweighted normalized MSEs. An empty index disables its entire source.

    Training uses the same differentiable voltage approximation as spme_training.
    The two optional losses compare labeled face transport and voltage changes
    over consecutive 5 s intervals. Initial state and inventory are hard constraints.
    """
    if len(set(extras)) != len(extras) or set(extras).difference(EXTRA_OBJECTIVES):
        raise ValueError("unsupported or repeated extra objective")
    if idx.ndim != 1 or virtual.ndim != 1 or not (idx.numel() or virtual.numel()):
        raise ValueError("supply nonempty training indices for at least one source")
    if extras and not idx.numel():
        raise ValueError("flux and voltage slope need labeled trajectories")
    losses = {}
    if virtual.numel():
        dc = model(batch["virtual_x"][virtual], batch["mass"])
        pde = residual(dc, batch["virtual_z"][virtual], batch)
        losses["pde"] = (pde / 0.01).square().mean()
    if idx.numel():
        delta = model(batch["x"][idx], batch["mass"])
        prediction = 1 + batch["z"][idx] + delta
        target = batch["salt"][idx]
        error_v = batch["base"][idx] - batch["voltage"][idx]
        error_v = error_v + (batch["gradient"][idx] * delta).sum(-1)
        losses["salt"] = ((prediction - target) / 0.01).square().mean()
        losses["voltage"] = (error_v / 0.0005).square().mean()
        if "flux" in extras:
            error = _flux(prediction, batch["left"]) - _flux(target, batch["left"])
            losses["flux"] = (error / 0.001).square().mean()
        if "voltage_slope" in extras:
            slope_v_s = error_v.diff(dim=1) / DT_S
            losses["voltage_slope"] = (slope_v_s / 0.0001).square().mean()
    return losses
