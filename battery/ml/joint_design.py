"""Matched spatial targets and voltage sensitivities for the joint study."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.ml.state_design import FIELDS, TRAIN, features, recipe
from battery.simulation.inference import ParameterFitSpec
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator, Trajectory

SPATIAL = tuple(
    name + " concentration [mol.m-3]"
    for name in (
        "Negative particle surface",
        "Positive particle surface",
        "Negative electrolyte",
        "Separator electrolyte",
        "Positive electrolyte",
    )
)
TRAIN_IDS = tuple((f, i) for f in TRAIN for i in range(8))
TEST_IDS = tuple((f, i) for f in ("stairs", "chirp") for i in range(2))


class JointStudy(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    seed: Literal[41607] = 41607
    train_draws: Literal[10] = 10
    test_draws: Literal[6] = 6
    minimum_pairs: Literal[8] = 8
    improvement: Literal[0.1] = 0.1
    fit: ParameterFitSpec = ParameterFitSpec(starts=((0.0,) * 4, (-0.15, 0.15, -0.15, 0.15)))

    def parameters(self, pair: tuple[str, int]) -> np.ndarray:
        if pair in TRAIN_IDS:
            key, n = TRAIN_IDS.index(pair), self.train_draws
        elif pair in TEST_IDS:
            key, n = len(TRAIN_IDS), self.test_draws
        else:
            raise ValueError("unknown recipe")
        return np.random.default_rng([self.seed, key]).uniform(
            -self.fit.log_bound, self.fit.log_bound, (n, 4)
        )

    def observation(self, row: int, target_v: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng([self.seed, 100, row])
        return target_v + rng.normal(0, self.fit.sensitivity.noise_sd_v, target_v.shape)


def joint_recipe(pair: tuple[str, int]) -> SimulationSpec:
    if pair in TRAIN_IDS:
        return recipe(*pair)
    if pair not in TEST_IDS:
        raise ValueError("unknown recipe")
    family, index = pair
    t = np.linspace(0, 1200, 81)
    if family == "stairs":
        levels = (
            (3.2, 0, 5.6, 1.7, 4.8, 2.6, 5.9, 0.3, 4.5, 2.5),
            (5.5, 2.7, 0, 4.3, 1.8, 5.2, 3.3, 0.2, 4.8, 2.1),
        )[index]
        discharge = np.asarray(levels)[np.minimum((t // 120).astype(int), 9)]
    else:
        a, b = (1 / 540, 1 / 210) if index == 0 else (1 / 210, 1 / 540)
        discharge = 3 + 2.75 * np.sin(2 * np.pi * (a * t + (b - a) * t**2 / 2400) + 0.7)
    return SimulationSpec(
        experiment=ProtocolProgram(
            protocol_id=f"joint-{family}-{index}", revision=1, time_s=t, current_a=-discharge
        )
    )


def spatial(trace: Trajectory) -> np.ndarray:
    """Time by field by through-thickness cell center, ordered as SPATIAL."""
    fields = [trace.fields[name] for name in SPATIAL]
    if any(x.shape != (20, len(trace.time_s)) or not np.isfinite(x).all() for x in fields):
        raise ValueError("require finite spatial profiles on the 20-point region grids")
    return np.stack([x.T for x in fields], axis=1)


@dataclass(frozen=True)
class JointBatch:
    q: np.ndarray
    x: np.ndarray
    target_v: np.ndarray
    low_j: np.ndarray
    high_j: np.ndarray
    low_mol_m3: np.ndarray
    high_mol_m3: np.ndarray


def generate(spec: JointStudy, pair: tuple[str, int]) -> JointBatch:
    base = joint_recipe(pair)
    low = Simulator(
        base.model_copy(update={"requested_fields": ("Voltage [V]", *FIELDS, *SPATIAL)}),
        COORDINATES,
    )
    high = Simulator(
        base.model_copy(
            update={"requested_fields": ("Voltage [V]", *SPATIAL), "model": ModelSpec(family="DFN")}
        ),
        COORDINATES,
    )
    q = spec.parameters(pair)
    a = [low.solve(z, derivatives=True) for z in q]
    b = [high.solve(z, derivatives=True) for z in q]
    return JointBatch(
        q,
        np.stack([features(base.experiment, r, z) for r, z in zip(a, q, strict=True)]),
        np.stack([r.voltage_v for r in b]),
        np.stack([r.jacobian_v for r in a]),
        np.stack([r.jacobian_v for r in b]),
        np.stack([spatial(r) for r in a]),
        np.stack([spatial(r) for r in b]),
    )
