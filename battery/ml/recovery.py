"""Fresh paired observations and local emulators for within-profile recovery."""

from typing import Literal

import numpy as np
from pydantic import Field

from battery.domain.base import DomainModel
from battery.ml.pilot import PilotSpec
from battery.simulation.parameters import COORDINATES


class RecoverySpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    stage: Literal["development", "confirmation"]
    draws: int = Field(default=6, ge=1, strict=True)
    pilot: PilotSpec = PilotSpec()

    @property
    def seed(self) -> int:
        return 20261216 if self.stage == "development" else 20261217

    def parameters(self) -> np.ndarray:
        bound = self.pilot.fit.log_bound
        return np.random.default_rng(self.seed).uniform(
            -bound, bound, (self.draws, len(COORDINATES))
        )

    def observations(self, row: int, voltage_v: np.ndarray) -> tuple[tuple[float, np.ndarray], ...]:
        sigma = self.pilot.fit.sensitivity.noise_sd_v
        rng = np.random.default_rng([self.seed, row, 1])
        return ((0.0, voltage_v), (sigma, voltage_v + rng.normal(0, sigma, voltage_v.shape)))
