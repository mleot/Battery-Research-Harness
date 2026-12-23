"""Offline half-cell prediction and whole-trajectory fallback to the reference SPM."""

from enum import Enum
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator
from scipy.integrate import simpson

from battery.domain.base import DomainModel
from battery.ml.particle import (
    RADII,
    SCALE,
    SECONDS,
    diffusion_constants,
    operator_field,
    reference_field,
)

Method = Literal["spm", "physics", "data", "hybrid"]


class LengthScale(float, Enum):
    smooth = 1.0
    rough = 0.1


class ParticleSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    mode: Method = Field(
        default="spm",
        description="spm solves PyBaMM directly. physics trains on residuals alone, data on 100 SPM profiles, hybrid on both.",
    )
    length_scale: LengthScale = Field(
        default=LengthScale.rough,
        description="Training current smoothness. Smaller values give more rapid changes.",
    )
    temporal_std: Literal[10, 100] | None = Field(
        default=None,
        description="Temporal Fourier standard deviation. Defaults to 10 for length 1 and 100 for length 0.1. Use 10 with length 0.1 for the follow-up.",
    )
    time_s: tuple[int, ...] = Field(
        min_length=2,
        max_length=601,
        description="Integer seconds spanning 0 to 600. Linear interpolation to 1 Hz.",
    )
    current_a: tuple[float, ...] = Field(
        min_length=2,
        max_length=601,
        description="Charging-positive amperes, starting at zero. Up to 2.5 A in either direction.",
    )
    include_field: bool = False
    max_spread_mol_m3: float = Field(
        default=50,
        ge=0,
        description="Maximum surface standard deviation over time across three models.",
    )
    max_inventory_error_mol_m3: float = Field(
        default=50,
        ge=0,
        description="Maximum allowed departure of volume-average concentration from integrated current.",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.length_scale == LengthScale.smooth and self.temporal_std == 100:
            raise ValueError("smooth training is only available with temporal_std 10")
        if (
            len(self.time_s) != len(self.current_a)
            or self.time_s[0] != 0
            or self.time_s[-1] != 600
            or any(np.diff(self.time_s) <= 0)
        ):
            raise ValueError("aligned samples from 0 through 600 s in increasing order required")
        if self.current_a[0] != 0 or max(map(abs, self.current_a)) > 2.5:
            raise ValueError("start at rest and stay within ±2.5 A")
        return self


class ParticlePrediction(DomainModel):
    used: Method
    initial_soc: float = Field(default=0.5, ge=0.5, le=0.5)
    parameter_set: Literal["Chen2020"] = "Chen2020"
    time_s: tuple[int, ...]
    surface_mol_m3: tuple[float, ...]
    radius_fraction: tuple[float, ...] = ()
    field_mol_m3: tuple[tuple[float, ...], ...] = Field(
        default=(), description="One time series per radius from center to surface."
    )
    candidate_spread_mol_m3: float | None = None
    candidate_inventory_error_mol_m3: float | None = None
    fallback_reasons: tuple[str, ...] = ()


def inventory_error(field: np.ndarray, current_a: np.ndarray) -> float:
    """Maximum volume-average error in mol/m³ on the fixed grid, using charge balance."""
    alpha, beta = diffusion_constants()
    mean = simpson(3 * RADII[:, None] ** 2 * field, x=RADII, axis=0)
    charge = np.r_[0, np.cumsum((current_a[:-1] + current_a[1:]) / 2)]
    expected = field[-1, 0] + SCALE * 3 * alpha * beta * charge / 600
    return float(np.max(abs(mean - expected)))


def assess_candidate(
    members: np.ndarray, current_a: np.ndarray, spec: ParticleSpec
) -> tuple[np.ndarray, float, float, list[str]]:
    """Check the whole dense trajectory even when clients request only sparse output."""
    field = members.mean(axis=0)
    spread = float(members[:, -1].std(axis=0).max())
    error = inventory_error(field, current_a)
    reasons = []
    if spread > spec.max_spread_mol_m3:
        reasons.append("ensemble_spread")
    if error > spec.max_inventory_error_mol_m3:
        reasons.append("inventory_error")
    return field, spread, error, reasons


def predict(
    spec: ParticleSpec, model: dict[str, np.ndarray] | None, initial_mol_m3: float | None
) -> ParticlePrediction:
    current = np.interp(SECONDS, spec.time_s, spec.current_a)
    reasons = []
    spread = error = None
    if spec.mode != "spm":
        if model is None or initial_mol_m3 is None:
            reasons.append("weights_unavailable")
        else:
            members = operator_field(model, initial_mol_m3, current[None, :], RADII)[:, 0]
            field, spread, error, reasons = assess_candidate(members, current, spec)
    if spec.mode == "spm" or reasons:
        field = reference_field(current)
    return ParticlePrediction(
        used="spm" if reasons else spec.mode,
        time_s=spec.time_s,
        surface_mol_m3=field[-1, list(spec.time_s)],
        radius_fraction=RADII if spec.include_field else (),
        field_mol_m3=field[:, list(spec.time_s)] if spec.include_field else (),
        candidate_spread_mol_m3=spread,
        candidate_inventory_error_mol_m3=error,
        fallback_reasons=tuple(reasons),
    )
