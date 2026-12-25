"""Model and measurement comparisons on an already aligned sample grid."""

from collections.abc import Sequence
from math import fsum, isfinite, sqrt
from typing import Self

from pydantic import Field, model_validator

from battery.domain.base import DomainModel


def voltage_residuals_mv(predicted_v: Sequence[float], reference_v: Sequence[float]) -> list[float]:
    """Return signed prediction minus reference in millivolts."""
    if len(predicted_v) != len(reference_v) or len(predicted_v) < 2:
        raise ValueError("expected aligned voltage trajectories")
    errors = [1000.0 * (pred - ref) for pred, ref in zip(predicted_v, reference_v, strict=True)]
    if not all(map(isfinite, errors)):
        raise ValueError("expected finite voltage residuals")
    return errors


class VoltageScore(DomainModel):
    count: int = Field(ge=2)
    rmse_mv: float = Field(ge=0)
    bias_mv: float
    max_absolute_mv: float = Field(ge=0)

    @model_validator(mode="after")
    def check_metrics(self) -> Self:
        if abs(self.bias_mv) > self.rmse_mv + 1e-9 or self.rmse_mv > self.max_absolute_mv + 1e-9:
            raise ValueError("inconsistent bias, RMSE and peak error")
        return self

    @classmethod
    def from_residuals(cls, errors_mv: Sequence[float]) -> Self:
        n = len(errors_mv)
        if n < 2 or not all(map(isfinite, errors_mv)):
            raise ValueError("expected at least two finite residuals")
        return cls(
            count=n,
            rmse_mv=sqrt(fsum(x * x for x in errors_mv) / n),
            bias_mv=fsum(errors_mv) / n,
            max_absolute_mv=max(map(abs, errors_mv)),
        )
