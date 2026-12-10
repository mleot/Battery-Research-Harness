"""DC resistance method configuration."""

from typing import Literal

from pydantic import Field, PositiveFloat

from battery.domain.base import DomainModel


class DCRSpec(DomainModel):
    """Settings for estimating DC resistance from a current pulse."""

    method_version: Literal["1.0"] = "1.0"
    measurement_times_s: tuple[PositiveFloat, ...] = Field(
        default=(0.1, 1.0, 10.0),
        min_length=1,
        description="Elapsed seconds after pulse onset at which to estimate resistance.",
    )
    baseline_window_s: PositiveFloat = Field(
        default=1.0, description="Duration of the baseline window before pulse onset."
    )
    minimum_current_change_a: PositiveFloat = 0.1
    interpolation: Literal["linear", "nearest"] = "linear"
    maximum_interpolation_gap_s: PositiveFloat = 0.2
    normalize_by_area: bool = Field(
        default=False, description="Request area-specific resistance using caller-supplied area."
    )
