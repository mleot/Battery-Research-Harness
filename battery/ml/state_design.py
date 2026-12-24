"""Paired SPMe and DFN trajectories for a protocol transfer experiment."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator, Trajectory

FIELDS = tuple(
    name + " [mol.m-3]"
    for electrode in ("negative", "positive")
    for name in (
        f"X-averaged {electrode} particle surface concentration",
        f"Average {electrode} particle concentration",
        f"X-averaged {electrode} electrolyte concentration",
    )
)
TRAIN = ("pulse", "wave")
TEST = ("stairs", "chirp")


class StateStudy(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    seed: Literal[31781] = 31781
    train_draws: Literal[10] = 10
    test_draws: Literal[6] = 6
    log_bound: Literal[0.25] = 0.25
    improvement: Literal[0.1] = 0.1
    minimum_pairs: Literal[8] = 8

    def parameters(self, family: str, index: int) -> np.ndarray:
        _check(family, index)
        # Share evaluation draws across recipes. Independent training draws per recipe.
        key = [self.seed, TRAIN.index(family), index] if family in TRAIN else [self.seed, 2]
        n = self.train_draws if family in TRAIN else self.test_draws
        return np.random.default_rng(key).uniform(-self.log_bound, self.log_bound, (n, 4))


def _check(family: str, index: int) -> None:
    if family not in TRAIN + TEST or index not in range(8 if family in TRAIN else 2):
        raise ValueError("unknown protocol or index")


def recipe(family: str, index: int) -> SimulationSpec:
    _check(family, index)
    t = np.linspace(0, 1200, 81)
    if family in TRAIN:
        period = (240, 360, 480, 600)[index % 4]
        scale = (0.78, 1.04)[index // 4]
        if family == "pulse":
            discharge = scale * np.where(t % period < 0.55 * period, 5.75, 0)
        else:
            discharge = scale * (2.7 + 2.6 * np.sin(2 * np.pi * t / period))
    elif family == "stairs":
        levels = [[5.6, 1, 4, 0, 3, 5, 2, 4.5], [1, 5, 3, 5.8, 2, 0, 5.5, 3]][index]
        discharge = np.asarray(levels)[np.minimum((t // 150).astype(int), 7)]
    else:
        # Sweep the instantaneous frequency linearly, reversing the sweep for recipe 2.
        f0, f1 = (1 / 600, 1 / 180) if index == 0 else (1 / 180, 1 / 600)
        discharge = 2.9 + 2.8 * np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t * t / 2400))
    return SimulationSpec(
        experiment=ProtocolProgram(
            protocol_id=f"{family}-{index}", revision=1, time_s=t, current_a=-discharge
        )
    )


def solvers(spec: SimulationSpec) -> tuple[Simulator, Simulator]:
    if spec.model != ModelSpec() or spec.requested_fields != ("Voltage [V]",):
        raise ValueError("require a voltage-only SPMe base recipe")
    low = spec.model_copy(update={"requested_fields": ("Voltage [V]", *FIELDS)})
    high = spec.model_copy(update={"model": ModelSpec(family="DFN")})
    return Simulator(low, COORDINATES), Simulator(high, COORDINATES)


@dataclass(frozen=True)
class StateBatch:
    features: np.ndarray
    spme_v: np.ndarray
    dfn_v: np.ndarray
    q: np.ndarray


def features(program: ProtocolProgram, result: Trajectory, q: np.ndarray) -> np.ndarray:
    """Causal features at each knot. Last six columns carry SPMe concentrations."""
    t, current = np.asarray(program.time_s), np.asarray(program.current_a)
    if not np.array_equal(t, result.time_s) or np.shape(q) != (4,):
        raise ValueError("expected aligned time and four log ratios")
    dt = np.diff(t)
    previous = np.r_[current[0], current[:-1]]
    mean = (previous + current) / 2
    charge_ah = np.cumsum(mean * np.r_[0, dt]) / 3600
    history = []
    for tau in (30, 120, 480):
        smoothed = np.zeros_like(t)
        for k, alpha in enumerate(np.exp(-dt / tau), 1):
            smoothed[k] = alpha * smoothed[k - 1] + (1 - alpha) * mean[k]
        history.append(smoothed)
    columns = [
        t,
        current,
        previous,
        charge_ah,
        *history,
        *np.broadcast_to(q, (len(t), 4)).T,
        result.voltage_v,
        *(result.fields[key] for key in FIELDS),
    ]
    if any(x.shape != t.shape or not np.isfinite(x).all() for x in columns):
        raise ValueError("expected finite scalar traces on the protocol grid")
    return np.column_stack(columns)


def generate(study: StateStudy, family: str, index: int) -> StateBatch:
    spec = recipe(family, index)
    low, high = solvers(spec)
    q = study.parameters(family, index)
    traces = [low.solve(row) for row in q]
    return StateBatch(
        np.stack([features(spec.experiment, r, x) for r, x in zip(traces, q, strict=True)]),
        np.stack([r.voltage_v for r in traces]),
        np.stack([high.solve(row).voltage_v for row in q]),
        q,
    )
