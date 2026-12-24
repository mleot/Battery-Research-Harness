"""Bounded inverse recovery shared by direct simulations and differentiable surrogates."""

from math import exp
from time import perf_counter
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import least_squares

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.parameter import ParameterEstimate, ScalarParameter
from battery.simulation.sensitivities import Response, SensitivitySpec, screen


class ParameterFitSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    log_bound: float = Field(default=0.25, gt=0, le=2)
    starts: tuple[tuple[float, ...], ...] = Field(min_length=1)
    max_evaluations: int = Field(default=32, ge=1, strict=True)
    sensitivity: SensitivitySpec = SensitivitySpec()

    @model_validator(mode="after")
    def _validate_starts(self) -> Self:
        if (
            not self.starts[0]
            or len({len(q) for q in self.starts}) != 1
            or any(abs(v) > self.log_bound for q in self.starts for v in q)
        ):
            raise ValueError("require aligned starting points inside bounds")
        return self


class FitAttempt(DomainModel):
    start: tuple[float, ...]
    solution: tuple[float, ...] | None = None
    rmse_v: float | None = None
    evaluations: int = 0
    failure: str | None = None


class ParameterFitResult(DomainModel):
    attempts: tuple[FitAttempt, ...]
    estimates: tuple[ParameterEstimate, ...]
    diagnostics: tuple[AnalysisWarning, ...]
    elapsed_s: float


def fit_parameters(
    response: Response,
    observations_v: np.ndarray,
    reference: tuple[ScalarParameter, ...],
    spec: ParameterFitSpec,
) -> ParameterFitResult:
    """Minimize voltage residuals. Keep failures and report local, unconstrained errors."""
    start_time = perf_counter()
    n = len(reference)
    observed = np.asarray(observations_v, dtype=float)
    if n != len(spec.starts[0]) or len({r.parameter_id for r in reference}) != n:
        raise ValueError("reference and starting point coordinates must align")
    if observed.ndim != 1 or observed.size < n or not np.isfinite(observed).all():
        raise ValueError("require finite voltage measurements on the model grid")
    attempts = []
    best = None
    cached_q = None
    cached_response = None
    scale = spec.sensitivity.noise_sd_v

    def evaluate(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal cached_q, cached_response
        if cached_response is None or not np.array_equal(q, cached_q):
            v, j = response(q)
            if v.shape != observed.shape or j.shape != (len(observed), n):
                raise ValueError("response does not align with voltage or parameters")
            cached_q = q.copy()
            cached_response = ((v - observed) / scale, j / scale)
        return cached_response

    for start in spec.starts:
        try:
            result = least_squares(
                lambda q: evaluate(q)[0],
                start,
                jac=lambda q: evaluate(q)[1],
                bounds=(-spec.log_bound, spec.log_bound),
                max_nfev=spec.max_evaluations,
            )
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            attempts.append(FitAttempt(start=start, failure=str(exc)))
            continue
        attempts.append(
            FitAttempt(
                start=start,
                solution=result.x,
                evaluations=result.nfev,
                rmse_v=scale * np.sqrt(np.mean(result.fun**2)),
                failure=None if result.success else result.message,
            )
        )
        if result.success and (best is None or result.cost < best.cost):
            best = result
    diagnostics = []
    estimates = []
    if best is None:
        diagnostics.append(
            AnalysisWarning(
                code="fit_failed", severity="error", message="No starting point converged"
            )
        )
    else:
        local = screen(best.jac * scale, spec.sensitivity)
        diagnostics.extend(local.diagnostics)
        bounded = np.any(best.active_mask)
        if bounded:
            diagnostics.append(
                AnalysisWarning(
                    code="at_bound", severity="warning", message="Solution touches search bounds"
                )
            )
        for i, (q, ref) in enumerate(zip(best.x, reference, strict=True)):
            estimates.append(
                ParameterEstimate(
                    log_ratio=q,
                    parameter=ScalarParameter(
                        parameter_id=ref.parameter_id,
                        unit=ref.unit,
                        value=ref.value * exp(q),
                        source="fit",
                    ),
                    log_standard_error=None
                    if bounded or local.log_standard_errors is None
                    else local.log_standard_errors[i],
                )
            )
    return ParameterFitResult(
        attempts=attempts,
        estimates=estimates,
        diagnostics=diagnostics,
        elapsed_s=perf_counter() - start_time,
    )
