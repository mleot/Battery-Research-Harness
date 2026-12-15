"""Short-time planar GITT from an isolated constant-current transient and two equilibria."""

from math import pi
from typing import Literal

import numpy as np
from pydantic import Field

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning


class GITTSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    geometry: Literal["planar_film"]
    thickness_m: float = Field(gt=0)
    pulse_duration_s: float = Field(gt=0)
    minimum_r_squared: float = Field(default=0.99, gt=0, le=1)
    maximum_fourier_number: float = Field(default=0.05, gt=0, le=0.1)
    current_tolerance_fraction: float = Field(default=0.01, ge=0, lt=1)


class TransportEstimate(DomainModel):
    diffusivity_m2_per_s: float | None = Field(default=None, gt=0)
    r_squared: float | None = None
    fourier_number: float | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()


def estimate_gitt(
    time_s: np.ndarray,
    current_a: np.ndarray,
    voltage_v: np.ndarray,
    *,
    equilibrium_before_v: float,
    equilibrium_after_v: float,
    spec: GITTSpec,
) -> TransportEstimate:
    """Fit E vs sqrt(t) after the IR jump. Equilibria must be established independently."""
    t, i, v = (np.asarray(x, dtype=float) for x in (time_s, current_a, voltage_v))

    def reject(code: str, message: str) -> TransportEstimate:
        return TransportEstimate(
            diagnostics=(AnalysisWarning(code=code, message=message, severity="error"),)
        )

    if (
        t.ndim != 1
        or t.shape != i.shape
        or t.shape != v.shape
        or len(t) < 4
        or not np.isfinite([t, i, v]).all()
        or not np.isfinite([equilibrium_before_v, equilibrium_after_v]).all()
        or t[0] < 0
        or np.any(np.diff(t) <= 0)
        or t[-1] > spec.pulse_duration_s
    ):
        return reject(
            "invalid_pulse_window", "Provide four or more aligned samples timed from pulse onset"
        )
    if (
        i.mean() == 0
        or np.max(np.abs(i - i.mean())) > abs(i.mean()) * spec.current_tolerance_fraction
    ):
        return reject("nonconstant_current", "Require one constant nonzero current pulse")
    delta = equilibrium_after_v - equilibrium_before_v
    x = np.sqrt(t)
    slope, offset = np.polyfit(x, v, 1)
    if delta * i.mean() <= 0 or slope * i.mean() <= 0 or np.ptp(v) == 0:
        return reject(
            "inconsistent_voltage",
            "Transient and equilibrium shifts must follow charging-positive current",
        )
    r2 = 1 - np.sum((v - offset - slope * x) ** 2) / np.sum((v - v.mean()) ** 2)
    if r2 < spec.minimum_r_squared:
        return reject("nonlinear_transient", "Voltage is insufficiently linear in square-root time")
    # Planar Weppner-Huggins approximation. The intercept absorbs a constant ohmic jump.
    d = 4 / pi * (spec.thickness_m * delta / (spec.pulse_duration_s * slope)) ** 2
    fourier = d * t[-1] / spec.thickness_m**2
    if fourier > spec.maximum_fourier_number:
        return reject(
            "outside_short_time", "Fitted window extends beyond the short-time approximation"
        )
    return TransportEstimate(diffusivity_m2_per_s=d, r_squared=r2, fourier_number=fourier)
