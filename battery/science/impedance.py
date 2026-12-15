"""Fit a series resistance plus a single parallel RC element to signed complex EIS."""

from typing import Literal

import numpy as np
from pydantic import Field
from scipy.optimize import least_squares

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning


class ImpedanceFitSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    circuit: Literal["R0+(R1||C1)"] = "R0+(R1||C1)"
    imaginary_convention: Literal["Im(Z)"] = "Im(Z)"
    weighting: Literal["uniform_complex"] = "uniform_complex"
    max_relative_rmse: float = Field(default=0.05, gt=0, lt=1)


class CircuitFit(DomainModel):
    r0_ohm: float = Field(gt=0)
    r1_ohm: float = Field(gt=0)
    tau_s: float = Field(gt=0)
    capacitance_f: float = Field(gt=0)
    corner_hz: float = Field(gt=0)
    rmse_ohm: float = Field(ge=0)


class ImpedanceFitResult(DomainModel):
    fit: CircuitFit | None = None
    diagnostics: tuple[AnalysisWarning, ...] = ()


def _invalid(message: str) -> ImpedanceFitResult:
    return ImpedanceFitResult(
        diagnostics=(
            AnalysisWarning(code="unsupported_spectrum", severity="error", message=message),
        )
    )


def fit_impedance(
    frequency_hz: np.ndarray,
    real_ohm: np.ndarray,
    imaginary_ohm: np.ndarray,
    spec: ImpedanceFitSpec,
) -> ImpedanceFitResult:
    """Require a resolved capacitive arc. Reject wrong signs and out-of-band poles."""
    f, re, im = (np.asarray(a, dtype=float) for a in (frequency_hz, real_ohm, imaginary_ohm))
    if (
        f.ndim != 1
        or f.shape != re.shape
        or f.shape != im.shape
        or not np.isfinite([f, re, im]).all()
    ):
        return _invalid("Expected aligned finite frequency, real and imaginary vectors")
    if len(np.unique(f)) < 5 or np.any(f <= 0) or np.any(re <= 0) or im.min() >= 0:
        return _invalid(
            "Require five distinct positive frequencies and a capacitive arc with signed Im(Z)"
        )
    peak = f[im.argmin()]
    if not f.min() < peak < f.max() or np.ptp(re) == 0:
        return _invalid(
            "Imaginary peak must be inside the measured band with nonconstant real part"
        )
    observed = re + 1j * im

    def residual(q: np.ndarray) -> np.ndarray:
        r0, r1, tau = np.exp(q)
        delta = r0 + r1 / (1 + 2j * np.pi * f * tau) - observed
        return np.concatenate((delta.real, delta.imag))

    initial = np.log([re.min(), np.ptp(re), 1 / (2 * np.pi * peak)])
    result = least_squares(residual, initial, gtol=1e-13, ftol=1e-13, xtol=1e-13)
    r0, r1, tau = np.exp(result.x)
    corner = 1 / (2 * np.pi * tau)
    rmse = np.linalg.norm(result.fun) / np.sqrt(len(f))
    if not result.success or not f.min() < corner < f.max() or rmse > spec.max_relative_rmse * r1:
        return _invalid("Single-RC fit failed the convergence, corner or normalized residual check")
    return ImpedanceFitResult(
        fit=CircuitFit(
            r0_ohm=r0, r1_ohm=r1, tau_s=tau, capacitance_f=tau / r1, corner_hz=corner, rmse_ohm=rmse
        )
    )
