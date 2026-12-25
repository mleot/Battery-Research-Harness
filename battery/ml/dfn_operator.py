"""Causal Chen2020 potential corrections on a fixed DFN finite-volume grid."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from battery.domain.protocol import ProtocolProgram
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.solver import Simulator, Trajectory

DT_S = 10
TIME_S = np.arange(0, 601, DT_S)
TAU_S = (5.0, 20.0, 60.0, 180.0, 600.0)
GROUPS = {
    "electrolyte": slice(0, 60),
    "negative_eta": slice(60, 80),
    "positive_eta": slice(80, 100),
    "terminal": slice(100, 101),
}
SIDES = ("Negative", "Positive")
FIELDS = (
    "Voltage [V]",
    "Electrolyte potential [V]",
    *(
        f"{side} {name} [V]"
        for side in SIDES
        for name in (
            "electrode reaction overpotential",
            "electrode potential",
            "electrode open-circuit potential",
            "current collector potential",
        )
    ),
)


def features(current_a: np.ndarray) -> np.ndarray:
    """Current, signed charge and causal first-order filters of piecewise linear drives."""
    i = np.asarray(current_a, dtype=float)
    if (
        i.ndim != 2
        or not i.shape[0]
        or not 2 <= i.shape[1] <= len(TIME_S)
        or not np.isfinite(i).all()
        or i[:, 0].any()
        or np.max(abs(i)) > 2
    ):
        raise ValueError("expected rested profiles up to 600 s at 10 s spacing within ±2 A")
    a = np.exp(-DT_S / np.array(TAU_S))
    b = (1 - a) * np.array(TAU_S) / DT_S
    history = np.zeros((*i.shape, len(a)))
    for k in range(1, i.shape[1]):
        history[:, k] = (
            a * history[:, k - 1] + (b - a) * i[:, k - 1, None] + (1 - b) * i[:, k, None]
        )
    charge_as = np.cumsum((i[:, 1:] + i[:, :-1]) * DT_S / 2, axis=1)
    equivalent_a = np.pad(charge_as, ((0, 0), (1, 0))) / 600
    return np.concatenate((i[..., None], equivalent_a[..., None], history), axis=-1) / 2


def potentials_mv(trace: Trajectory, *, dfn: bool) -> np.ndarray:
    """Time × 101. Reference potentials to the negative current collector."""
    n = len(trace.time_s)
    if not np.array_equal(trace.time_s, TIME_S[:n]) or trace.voltage_v.shape != (n,):
        raise ValueError("unaligned voltage or time grid")

    def field(name: str, size: int = 0) -> np.ndarray:
        value = trace.fields[f"{name} [V]"]
        if value.shape != ((size, n) if size else (n,)) or not np.isfinite(value).all():
            raise ValueError(f"wrong shape or nonfinite {name}")
        return value

    zero = field("Negative current collector potential")
    voltage = field("Positive current collector potential") - zero
    if not np.allclose(voltage, trace.voltage_v, rtol=0, atol=1e-7):
        raise ValueError("terminal voltage does not match collector potential difference")
    liquid = field("Electrolyte potential", 60)
    rows = [liquid - zero]
    for side, start in zip(SIDES, (0, 40), strict=True):
        reaction = field(f"{side} electrode reaction overpotential", 20)
        # SPMe's reduced kinetics uses an approximation to this local DFN identity.
        if dfn:
            solid = field(f"{side} electrode potential", 20)
            ocp = field(f"{side} electrode open-circuit potential", 20)
            if not np.allclose(
                reaction, solid - liquid[start : start + 20] - ocp, rtol=0, atol=1e-7
            ):
                raise ValueError("inconsistent local DFN reaction overpotential")
        rows.append(reaction)
    return 1000 * np.vstack([*rows, voltage]).T


def solve_mv(current_a: np.ndarray, *, dfn: bool) -> np.ndarray:
    """Return native PyBaMM field values, in mV, for a single charging-positive drive."""
    features(current_a[None, :])
    spec = SimulationSpec(
        model=ModelSpec(family="DFN" if dfn else "SPMe"),
        initial_soc=0.55,
        experiment=ProtocolProgram(
            protocol_id="dfn-spatial",
            revision=1,
            time_s=TIME_S[: len(current_a)],
            current_a=current_a,
        ),
        requested_fields=FIELDS,
    )
    result = Simulator(spec, temperature_k=298.15, initial_step_s=1e-7).solve()
    return potentials_mv(result, dfn=dfn)


@dataclass(frozen=True)
class Design:
    """Frozen CPU comparison. Hold out whole trajectories, including two new families."""

    seeds: tuple[int, ...] = (413, 417, 419)
    steps: int = 600
    width: int = 32
    rank: int = 12

    def __post_init__(self) -> None:
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or any(
                type(v) is not int or v <= 0
                for v in (*self.seeds, self.steps, self.width, self.rank)
            )
        ):
            raise ValueError("positive dimensions and distinct positive seeds required")


def _network(design: Design, seed: int) -> nn.Sequential:
    # The learned grid trunk spans all 101 outputs. Bias-free layers preserve rest.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return nn.Sequential(
            nn.Linear(7, design.width, bias=False),
            nn.SiLU(),
            nn.Linear(design.width, design.rank, bias=False),
            nn.Linear(design.rank, 101, bias=False),
        )


@dataclass(frozen=True)
class Operator:
    scale_mv: np.ndarray
    linear_mv: np.ndarray
    members: tuple[nn.Sequential, ...]

    @torch.no_grad()
    def corrections_mv(self, current_a: np.ndarray) -> dict[str, np.ndarray]:
        """Matched linear correction and ensemble prediction, without DFN inputs."""
        x = features(current_a)
        tensor = torch.tensor(x, dtype=torch.float32)
        mean = torch.stack([m(tensor) for m in self.members]).mean(0).numpy()
        if not np.isfinite(mean).all():
            raise FloatingPointError("nonfinite neural correction")
        return dict(linear=x @ self.linear_mv, neural=mean * self.scale_mv)

    def predict_mv(self, current_a: np.ndarray) -> np.ndarray:
        """One SPMe solve plus the mean neural correction for a single drive."""
        return solve_mv(current_a, dfn=False) + self.corrections_mv(current_a[None, :])["neural"][0]

    def arrays(self) -> dict[str, np.ndarray]:
        return dict(
            scale_mv=self.scale_mv,
            linear_mv=self.linear_mv,
            **{
                f"{i}.{k}": v.detach().numpy()
                for i, m in enumerate(self.members)
                for k, v in m.state_dict().items()
            },
        )


def restore(design: Design, arrays: dict[str, np.ndarray]) -> Operator:
    members = tuple(_network(design, seed) for seed in design.seeds)
    op = Operator(arrays["scale_mv"], arrays["linear_mv"], members)
    if (
        op.scale_mv.shape != (101,)
        or op.linear_mv.shape != (7, 101)
        or np.any(op.scale_mv <= 0)
        or set(arrays) != set(op.arrays())
        or not all(np.isfinite(a).all() for a in arrays.values())
    ):
        raise ValueError("invalid DFN operator arrays")
    for i, model in enumerate(members):
        model.load_state_dict({k: torch.from_numpy(arrays[f"{i}.{k}"]) for k in model.state_dict()})
        model.eval()
    return op


def fit(design: Design, current_a: np.ndarray, discrepancy_mv: np.ndarray) -> Operator:
    """Equal mean-square weight for each field after train-only RMS normalization."""
    x = features(current_a)
    if discrepancy_mv.shape != (*x.shape[:2], 101) or not np.isfinite(discrepancy_mv).all():
        raise ValueError("expected finite DFN minus SPMe labels aligned to the drives")
    scale = np.empty(101)
    for group in GROUPS.values():
        scale[group] = max(np.sqrt(np.mean(discrepancy_mv[..., group] ** 2)), 1e-6)
    linear = np.linalg.lstsq(x.reshape(-1, 7), discrepancy_mv.reshape(-1, 101), rcond=None)[0]
    train, target = (torch.tensor(v, dtype=torch.float32) for v in (x, discrepancy_mv / scale))
    members = []
    for seed in design.seeds:
        model = _network(design, seed)
        adam = torch.optim.Adam(model.parameters(), lr=0.01)
        for step in range(design.steps):
            adam.param_groups[0]["lr"] = 0.01 * 0.4 ** (step * 3 // design.steps)
            adam.zero_grad(set_to_none=True)
            error = (model(train) - target).square()
            loss = sum(error[..., group].mean() for group in GROUPS.values()) / len(GROUPS)
            loss.backward()
            adam.step()
        if not all(torch.isfinite(t).all() for t in model.parameters()):
            raise FloatingPointError("nonfinite DFN correction weights")
        members.append(model.eval())
    return Operator(scale, linear, tuple(members))


def profiles(split: str) -> dict[str, np.ndarray]:
    """Train on ramps and waves. Test on independent ramps, reversals and chirps."""
    if split not in ("train", "test"):
        raise ValueError("unknown split")
    rng = np.random.default_rng(829003 if split == "train" else 829004)
    t = TIME_S
    rows = {}
    families = ("ramp", "wave") if split == "train" else ("ramp", "reversal", "chirp")
    for family in families:
        for i in range(12 if split == "train" else 4):
            if family == "ramp":
                drive = np.interp(t, t[::6], rng.uniform(-2, 2, 11))
            elif family == "reversal":
                drive = (-1) ** (i + t // 90) * rng.uniform(0.6, 1.9, size=7)[t // 90]
            else:
                f = rng.uniform(1 / 400, 1 / 120)
                end = f if family == "wave" else 1 / 55
                phase = 2 * np.pi * (f * t + (end - f) * t**2 / 1200) + rng.uniform(0, 2 * np.pi)
                drive = rng.uniform(-0.5, 0.5) + 1.5 * np.sin(phase)
            drive[0] = 0
            rows[f"{family}-{i:02d}"] = drive
    return rows


def errors_mv(prediction: np.ndarray, reference: np.ndarray) -> dict:
    if (
        prediction.shape != reference.shape
        or reference.shape[-2:] != (len(TIME_S), 101)
        or not np.isfinite(prediction).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("expected aligned 600 s predictions and references")
    error = prediction - reference
    return {name: float(np.sqrt(np.mean(error[..., group] ** 2))) for name, group in GROUPS.items()}
