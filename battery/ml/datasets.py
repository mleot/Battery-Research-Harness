"""Trajectory-level transfer splits, with explicit SI features and targets."""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText, Revision
from battery.domain.parameter import ScalarParameter
from battery.domain.provenance import ArtifactRef
from battery.simulation.models import SimulationSpec

Family = Literal["pulse", "wave"]


class SplitSpec(DomainModel):
    seed: int = Field(ge=0, strict=True)
    train: tuple[int, ...] = Field(min_length=1)
    test: tuple[int, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _indices(self) -> Self:
        all_rows = self.train + self.test
        if min(all_rows) < 0 or len(set(all_rows)) != len(all_rows):
            raise ValueError("trajectory indices must be distinct and nonnegative")
        return self


class MLDatasetManifest(DomainModel):
    dataset_id: NonBlankText
    revision: Revision = 1
    simulations: tuple[SimulationSpec, ...] = Field(min_length=1)
    reference: tuple[ScalarParameter, ...] = Field(min_length=1)
    split: SplitSpec
    samples: ArtifactRef
    axes: Literal["current_a, voltage_v: NT; time_s: T; q: NP; jacobian_v: NTP; program: N"] = (
        "current_a, voltage_v: NT; time_s: T; q: NP; jacobian_v: NTP; program: N"
    )


@dataclass(frozen=True)
class Trajectories:
    time_s: np.ndarray
    current_a: np.ndarray
    q: np.ndarray
    voltage_v: np.ndarray
    jacobian_v: np.ndarray
    program: np.ndarray

    def __post_init__(self) -> None:
        n, t = self.voltage_v.shape
        if (
            self.time_s.shape != (t,)
            or t < 2
            or self.time_s[0] != 0
            or np.any(np.diff(self.time_s) <= 0)
            or self.current_a.shape != (n, t)
            or self.q.ndim != 2
            or self.q.shape[0] != n
            or self.jacobian_v.shape != (n, t, self.q.shape[1])
            or self.program.shape != (n,)
            or self.program.dtype.kind not in "iu"
            or np.any(self.program < 0)
            or not all(np.isfinite(a).all() for a in vars(self).values())
        ):
            raise ValueError("misaligned or non-finite trajectory data")

    def validate_manifest(self, manifest: MLDatasetManifest) -> None:
        self.validate_split(manifest.split)
        if len(manifest.reference) != self.q.shape[1] or self.program.max() >= len(
            manifest.simulations
        ):
            raise ValueError("invalid reference or simulation index")
        for i, idx in enumerate(self.program):
            recipe = manifest.simulations[idx].experiment
            if not np.array_equal(self.time_s, recipe.time_s) or not np.array_equal(
                self.current_a[i], recipe.current_a
            ):
                raise ValueError("sample grid or current differs from manifest")

    def validate_split(self, split: SplitSpec) -> None:
        if set(split.train + split.test) != set(range(len(self.q))):
            raise ValueError("assign each trajectory exactly once")
        for name, values in (
            ("parameter draw", self.q),
            ("profile", self.current_a),
            ("program", self.program[:, None]),
        ):
            train = {tuple(values[i]) for i in split.train}
            if any(tuple(values[i]) in train for i in split.test):
                raise ValueError(f"{name} leakage across transfer split")


class Preprocessing(DomainModel):
    voltage_mean_v: float
    voltage_scale_v: float = Field(gt=0)
    current_scale_a: float = Field(gt=0)
    duration_s: float = Field(gt=0)
    jacobian_scale_v: float = Field(gt=0)


def fit_preprocessing(data: Trajectories, split: SplitSpec) -> Preprocessing:
    data.validate_split(split)
    train = list(split.train)
    v = data.voltage_v[train]
    return Preprocessing(
        voltage_mean_v=v.mean(),
        voltage_scale_v=v.std(),
        current_scale_a=np.abs(data.current_a[train]).max(),
        duration_s=data.time_s[-1],
        jacobian_scale_v=np.sqrt(np.mean(data.jacobian_v[train] ** 2)),
    )
