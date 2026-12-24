"""Backend-independent physical quantities and their fitted values."""

from typing import Literal, Self

from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText


class ParameterDefinition(DomainModel):
    parameter_id: NonBlankText
    scope: Literal["negative_electrode", "positive_electrode"]
    quantity: Literal["particle_radius", "particle_diffusivity"]
    unit: Literal["m", "m2/s"]

    @model_validator(mode="after")
    def _units(self) -> Self:
        if (self.quantity == "particle_radius") != (self.unit == "m"):
            raise ValueError("unit does not match parameter quantity")
        return self


class ScalarParameter(DomainModel):
    parameter_id: NonBlankText
    value: float = Field(gt=0)
    unit: NonBlankText
    source: NonBlankText | None = None


class ParameterEstimate(DomainModel):
    parameter: ScalarParameter
    log_ratio: float
    log_standard_error: float | None = Field(default=None, ge=0)
