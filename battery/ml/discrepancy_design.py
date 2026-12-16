"""Frozen design for a paired multi-fidelity inverse study."""

from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.ml.datasets import Family
from battery.ml.pilot import protocol
from battery.simulation.inference import ParameterFitSpec
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES


class DiscrepancySpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    amplitude: float = Field(default=0.925, gt=0)
    calibration_seed: int = Field(default=271828, ge=0, strict=True)
    evaluation_seed: int = Field(default=271829, ge=0, strict=True)
    calibration_count: int = Field(default=24, ge=10, strict=True)
    draws: int = Field(default=6, ge=4, strict=True)
    fit: ParameterFitSpec = ParameterFitSpec(starts=((0.0,) * 4, (-0.15, 0.15, -0.15, 0.15)))
    improvement: float = Field(default=0.1, gt=0, lt=1)
    minimum_pairs: int = Field(default=4, ge=4, strict=True)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.calibration_seed == self.evaluation_seed or self.draws < self.minimum_pairs:
            raise ValueError("require separate calibration and evaluation draws and enough pairs")
        if len(self.fit.starts[0]) != len(COORDINATES) or len(set(self.fit.starts)) < 2:
            raise ValueError("require distinct four-coordinate starts")
        return self

    def recipe(self, family: Family, model: Literal["SPMe", "DFN"]) -> SimulationSpec:
        return protocol(family, self.amplitude).model_copy(
            update={"model": ModelSpec(family=model)}
        )

    def parameters(self, *, calibration: bool) -> np.ndarray:
        n, seed = (
            (self.calibration_count, self.calibration_seed)
            if calibration
            else (self.draws, self.evaluation_seed)
        )
        return np.random.default_rng(seed).uniform(
            -self.fit.log_bound, self.fit.log_bound, (n, len(COORDINATES))
        )

    def observations(
        self, family: Family, row: int, clean_v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= row < self.draws or clean_v.ndim != 1 or not np.isfinite(clean_v).all():
            raise ValueError("expected a valid draw and finite voltage trace")
        rng = np.random.default_rng([self.evaluation_seed, row, ("pulse", "wave").index(family), 1])
        return clean_v, clean_v + rng.normal(0, self.fit.sensitivity.noise_sd_v, clean_v.shape)
