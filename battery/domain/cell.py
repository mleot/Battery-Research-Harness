"""Cell design revisions and manufactured specimens."""

from datetime import datetime
from typing import Literal, Self

from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText, Revision


class ElectrodeDesign(DomainModel):
    """Intended material and geometry for one electrode."""

    material_id: NonBlankText
    thickness_um: float | None = Field(default=None, gt=0)
    loading_mg_cm2: float | None = Field(default=None, gt=0)
    porosity: float | None = Field(default=None, ge=0, le=1)
    active_mass_fraction: float | None = Field(default=None, ge=0, le=1)
    active_area_cm2: float | None = Field(default=None, gt=0)


class CellDesign(DomainModel):
    """The nominal composition and construction at a specific design revision."""

    design_id: NonBlankText
    revision: Revision
    form_factor: Literal["pouch", "coin", "cylindrical", "prismatic"]
    negative_electrode: ElectrodeDesign
    positive_electrode: ElectrodeDesign
    electrolyte_id: NonBlankText | None = None
    nominal_capacity_ah: float = Field(gt=0)
    voltage_limits_v: tuple[float, float]

    @model_validator(mode="after")
    def _validate_voltage_limits(self) -> Self:
        lower, upper = self.voltage_limits_v
        if lower >= upper:
            raise ValueError(
                "voltage_limits_v must contain a lower bound followed by an upper bound"
            )
        return self


class Cell(DomainModel):
    """One manufactured specimen linked to its intended design revision."""

    cell_id: NonBlankText
    design_id: NonBlankText
    design_revision: Revision
    batch_id: NonBlankText
    manufacturing_date: datetime | None = None
    measured_capacity_ah: float | None = Field(default=None, gt=0)
