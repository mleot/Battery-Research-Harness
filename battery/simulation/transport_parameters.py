"""Bounded variations of a Chen2020 porous stack and particle parameters."""

from typing import Annotated, Literal

import numpy as np
import pybamm
from pydantic import Field

from battery.domain.base import DomainModel
from battery.simulation.parameters import BACKEND_KEYS, COORDINATES

REGIONS = ("Negative electrode", "Separator", "Positive electrode")
LogRatio = Annotated[float, Field(ge=-0.5, le=0.5)]


class PorousStack(DomainModel):
    """Porosity replaces inert volume. Keep the Chen2020 active fractions fixed."""

    negative_porosity: float = Field(default=0.25, ge=0.15, le=0.25)
    separator_porosity: float = Field(default=0.47, ge=0.25, le=0.65)
    positive_porosity: float = Field(default=0.335, ge=0.20, le=0.335)
    separator_thickness_m: float = Field(default=12e-6, ge=6e-6, le=30e-6)

    def apply(self, values: pybamm.ParameterValues) -> None:
        for region, fraction in zip(
            REGIONS,
            (self.negative_porosity, self.separator_porosity, self.positive_porosity),
            strict=True,
        ):
            if (
                region != "Separator"
                and fraction + values[f"{region} active material volume fraction"] > 1
            ):
                raise ValueError("porosity and active fraction exceed electrode volume")
            values[f"{region} porosity"] = fraction
        values["Separator thickness [m]"] = self.separator_thickness_m


class TransportParameters(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    initial_soc: float = Field(ge=0.4, le=0.7)
    temperature_c: float = Field(default=25.0, ge=15, le=35)
    log_ratios: tuple[LogRatio, LogRatio, LogRatio, LogRatio] = Field(
        default=(0.0,) * 4,
        description="Natural log ratios to Chen2020 in D_n, D_p, R_n, R_p order.",
    )
    stack: PorousStack = PorousStack()

    def apply(self, values: pybamm.ParameterValues) -> None:
        self.stack.apply(values)
        for coordinate, q in zip(COORDINATES, self.log_ratios, strict=True):
            key = BACKEND_KEYS[coordinate]
            values[key] *= float(np.exp(q))
