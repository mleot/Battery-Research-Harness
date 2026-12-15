"""Scalar Chen2020 overrides with explicit units and stable log coordinates."""

from typing import Literal, Self

from pydantic import model_validator

from battery.domain.base import DomainModel, Revision
from battery.domain.parameter import ParameterDefinition, ScalarParameter

Coordinate = Literal["D_n", "D_p", "R_n", "R_p"]
COORDINATES: tuple[Coordinate, ...] = ("D_n", "D_p", "R_n", "R_p")
DEFINITIONS = {
    key: ParameterDefinition(
        parameter_id=key,
        scope="negative_electrode" if key.endswith("_n") else "positive_electrode",
        quantity="particle_radius" if key.startswith("R") else "particle_diffusivity",
        unit="m" if key.startswith("R") else "m2/s",
    )
    for key in COORDINATES
}
BACKEND_KEYS = {
    "D_n": "Negative particle diffusivity [m2.s-1]",
    "D_p": "Positive particle diffusivity [m2.s-1]",
    "R_n": "Negative particle radius [m]",
    "R_p": "Positive particle radius [m]",
}


class ParameterSet(DomainModel):
    base_reference: Literal["Chen2020"] = "Chen2020"
    revision: Revision = 1
    values: tuple[ScalarParameter, ...] = ()

    @model_validator(mode="after")
    def _overrides(self) -> Self:
        if len({v.parameter_id for v in self.values}) != len(self.values):
            raise ValueError("duplicate parameter_id")
        for v in self.values:
            if v.parameter_id not in DEFINITIONS or v.unit != DEFINITIONS[v.parameter_id].unit:
                raise ValueError(f"unsupported parameter or unit for {v.parameter_id}")
        return self
