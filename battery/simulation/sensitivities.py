"""Noise-weighted local identifiability and independent log-coordinate checks."""

from collections.abc import Callable
from typing import Literal

import numpy as np
from pydantic import Field

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning
from battery.simulation.solver import Simulator

Response = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class SensitivitySpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    noise_sd_v: float = Field(default=0.00025, gt=0)
    max_log_sd: float = Field(default=0.1, gt=0)
    difference_step: float = Field(default=0.005, gt=0, lt=1)
    max_relative_error: float = Field(default=0.02, gt=0)


class SensitivityResult(DomainModel):
    singular_values: tuple[float, ...]
    fisher: tuple[tuple[float, ...], ...]
    unresolved_directions: tuple[tuple[float, ...], ...]
    log_standard_errors: tuple[float, ...] | None
    diagnostics: tuple[AnalysisWarning, ...]


def screen(jacobian_v: np.ndarray, spec: SensitivitySpec) -> SensitivityResult:
    """Assume independent Gaussian voltage errors with known common variance."""
    j = np.asarray(jacobian_v, dtype=float) / spec.noise_sd_v
    if j.ndim != 2 or not min(j.shape) or not np.isfinite(j).all():
        raise ValueError("expected a finite time by parameter Jacobian")
    _, singular, vt = np.linalg.svd(j, full_matrices=j.shape[0] < j.shape[1])
    singular = np.pad(singular, (0, j.shape[1] - len(singular)))
    weak = vt[singular < 1 / spec.max_log_sd]
    errors = None
    if singular[-1] > singular[0] * max(j.shape) * np.finfo(float).eps:
        errors = np.linalg.norm(vt.T / singular, axis=1)
    warnings = (
        (
            AnalysisWarning(
                code="unresolved_directions",
                severity="warning",
                message=f"{len(weak)} directions exceed the local log uncertainty limit",
            ),
        )
        if len(weak)
        else ()
    )
    return SensitivityResult(
        singular_values=singular,
        fisher=j.T @ j,
        unresolved_directions=weak,
        log_standard_errors=errors,
        diagnostics=warnings,
    )


def check_derivatives(
    simulator: Simulator, q: np.ndarray, spec: SensitivitySpec
) -> tuple[float, ...]:
    """Relative L2 error per column against central differences in log space."""
    _, jac = simulator.response(q)
    h = spec.difference_step
    errors = []
    for direction, column in zip(np.eye(len(q)), jac.T, strict=True):
        plus = simulator.solve(q + h * direction).voltage_v
        minus = simulator.solve(q - h * direction).voltage_v
        reference = (plus - minus) / (2 * h)
        errors.append(
            float(np.linalg.norm(reference - column) / max(np.linalg.norm(reference), 1e-12))
        )
    return tuple(errors)
