"""Independent multi-condition training, calibration and evaluation trajectories."""

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.ml.joint_design import SPATIAL, joint_recipe, spatial
from battery.ml.state_design import FIELDS, recipe
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.neural import SALT, features
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator

Split = Literal["train", "calibration", "test"]
REACTION = tuple(
    f"{side} electrode volumetric interfacial current density [A.m-3]"
    for side in ("Negative", "Positive")
)


class Case(DomainModel):
    split: Split
    soc: float
    temperature_c: float
    sign: Literal[-1, 1]
    profile: str
    index: int
    amplitude: float
    q: tuple[float, float, float, float]

    def experiment(self) -> ProtocolProgram:
        source = (
            recipe(self.profile, self.index)
            if self.split == "train"
            else joint_recipe((self.profile, self.index))
        )
        program = source.experiment
        return ProtocolProgram(
            protocol_id=f"{self.split}-{self.profile}-{self.index}-{self.sign}-{self.amplitude:g}",
            revision=1,
            time_s=program.time_s,
            current_a=self.sign * self.amplitude * np.abs(program.current_a),
        )


def cases(split: Split) -> list[Case]:
    rng = np.random.default_rng({"train": 72001, "calibration": 72002, "test": 72003}[split])
    socs = {
        "train": (0.30, 0.45, 0.60, 0.75),
        "calibration": (0.35, 0.50, 0.65, 0.72),
        "test": (0.40, 0.75),
    }[split]
    names = ("pulse", "wave") if split == "train" else ("stairs", "chirp")
    factors = {
        "train": (0.16, 0.2, 0.25, 0.28, 0.30),
        "calibration": (0.24,),
        "test": (0.25, 0.25, 0.25),
    }[split]
    result = []
    for soc, temp, sign, name in product(socs, (10.0, 25.0, 40.0), (-1, 1), names):
        for factor in factors:
            index = int(rng.integers(0, 4)) if split == "train" else int(split == "calibration")
            result.append(
                Case(
                    split=split,
                    soc=soc,
                    temperature_c=temp,
                    sign=sign,
                    profile=name,
                    index=index,
                    amplitude=factor,
                    q=rng.uniform(-0.25, 0.25, 4),
                )
            )
    return result


@dataclass(frozen=True)
class Example:
    x: np.ndarray
    live: np.ndarray
    delta_mv: np.ndarray
    delta_mol_m3: np.ndarray
    reaction_a_m3: np.ndarray
    spme_v: np.ndarray
    dfn_v: np.ndarray
    low_fields: np.ndarray
    high_fields: np.ndarray


def generate(case: Case) -> Example:
    program = case.experiment()
    q = np.asarray(case.q)
    temp = case.temperature_c + 273.15
    spec = SimulationSpec(
        experiment=program,
        initial_soc=case.soc,
        requested_fields=("Voltage [V]", *FIELDS, SALT[1], *SPATIAL),
    )
    low = Simulator(spec, COORDINATES, temperature_k=temp).solve(q)
    high_spec = spec.model_copy(
        update={
            "model": ModelSpec(family="DFN"),
            "requested_fields": ("Voltage [V]", *SPATIAL, *REACTION),
        }
    )
    high = Simulator(high_spec, COORDINATES, temperature_k=temp).solve(q)
    x = features(spec, low, q, case.temperature_c)
    a, b = spatial(low), spatial(high)
    live = x.copy()
    # DFN electrolyte averages supervise the vector field along the reference trajectory.
    live[:, 6:9] = b[:, 2:].mean(-1)
    reaction = np.stack([high.fields[key].T for key in REACTION], axis=1)
    return Example(
        x,
        live,
        1000 * (high.voltage_v - low.voltage_v),
        b - a,
        reaction,
        low.voltage_v,
        high.voltage_v,
        a,
        b,
    )
