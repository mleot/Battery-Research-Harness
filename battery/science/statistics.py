"""Descriptive capacity fade for one cell under comparable cycling conditions."""

from typing import Literal

import numpy as np
from pydantic import Field
from scipy.stats import linregress

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning


class FadeSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    maximum_rate_spread_fraction: float = Field(default=0.02, ge=0, lt=1)


class FadeResult(DomainModel):
    intercept_ah: float | None = None
    slope_ah_per_cycle: float | None = None
    retention_fraction: float | None = None
    residual_rmse_ah: float | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()


def capacity_trend(
    cycle_index: np.ndarray,
    discharge_ah: np.ndarray,
    mean_discharge_current_a: np.ndarray,
    spec: FadeSpec,
) -> FadeResult:
    """Regress against actual cycle numbers. A negative slope denotes capacity loss."""
    x, q, i = (
        np.asarray(a, dtype=float) for a in (cycle_index, discharge_ah, mean_discharge_current_a)
    )
    if (
        x.ndim != 1
        or x.shape != q.shape
        or x.shape != i.shape
        or len(x) < 3
        or not np.isfinite([x, q, i]).all()
        or np.any(x < 0)
        or np.any(x != np.floor(x))
        or np.any(np.diff(x) <= 0)
        or np.any(q <= 0)
        or np.any(i <= 0)
        or np.ptp(i) > abs(i.mean()) * spec.maximum_rate_spread_fraction
    ):
        return FadeResult(
            diagnostics=(
                AnalysisWarning(
                    code="incomparable_cycles",
                    severity="error",
                    message="Require at least three ordered cycles at comparable discharge current magnitudes",
                ),
            )
        )
    fit = linregress(x, q)
    return FadeResult(
        intercept_ah=fit.intercept,
        slope_ah_per_cycle=fit.slope,
        retention_fraction=q[-1] / q[0],
        residual_rmse_ah=np.sqrt(np.mean((q - fit.intercept - fit.slope * x) ** 2)),
    )
