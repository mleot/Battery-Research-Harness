"""Discrete constraints for Chen2020 fields on the original joint-study mesh."""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.simulation.feedback import ElectrolyteGrid
from battery.simulation.models import ModelSpec, build_model

RADIAL = tuple(f"X-averaged {k} particle concentration [mol.m-3]" for k in ("negative", "positive"))


class FieldOptions(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    arm: Literal["joint", "spatial"] = "joint"
    restore_initial: bool = True
    conserve_lithium: bool = True
    enforce_boundaries: bool = True
    limit_solid: bool = False
    feedback_tau_s: float | None = Field(default=None, gt=0)
    tolerance: float = Field(default=1e-8, gt=0, le=1e-4)
    allow_transfer: bool = False

    @model_validator(mode="after")
    def _require_constrained_target(self) -> Self:
        if self.limit_solid and not self.conserve_lithium:
            raise ValueError("solid limiter requires the conservative radial extension")
        if self.feedback_tau_s is not None and not (
            self.restore_initial and self.conserve_lithium and self.enforce_boundaries
        ):
            raise ValueError("feedback requires initial, inventory and boundary constraints")
        return self


@dataclass(frozen=True)
class Geometry:
    electrolyte: ElectrolyteGrid
    maximum_mol_m3: np.ndarray

    @classmethod
    def chen(cls) -> "Geometry":
        _, values = build_model(ModelSpec())
        return cls(
            ElectrolyteGrid.from_values(values),
            np.array(
                [
                    values[f"Maximum concentration in {k} electrode [mol.m-3]"]
                    for k in ("negative", "positive")
                ]
            ),
        )


class FieldChecks(DomainModel):
    initial_mol_m3: float
    electrolyte_inventory_relative: float
    boundary_residual_mol_m3: float
    particle_average_shift_mol_m3: float | None
    in_bounds: bool


@dataclass(frozen=True)
class FieldResult:
    concentration_mol_m3: np.ndarray
    radial_mol_m3: np.ndarray | None
    limited_positions: int
    before: FieldChecks
    after: FieldChecks


def boundary_rows(grid: ElectrolyteGrid) -> np.ndarray:
    """Cell-center stencils for insulated collectors and two material interfaces."""
    a = np.zeros((6, 60))
    # A quadratic through the nearest three centers has zero derivative at the face.
    a[0, :3] = (-2, 3, -1)
    a[1, -3:] = (-1, 3, -2)
    for i, end in enumerate((20, 40)):
        # Linear face extrapolation on each side. Shared D(c,T) cancels
        # at a common interface concentration in isothermal Chen2020.
        a[2 + 2 * i, end - 2 : end + 2] = (-0.5, 1.5, -1.5, 0.5)
        left, right = (grid.transport / grid.width_m)[i : i + 2]
        a[3 + 2 * i, end - 2 : end + 2] = (-left, left, right, -right)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _diagnose(
    fields: np.ndarray,
    reference: np.ndarray,
    geometry: Geometry,
    radial: np.ndarray | None,
    base_radial: np.ndarray,
) -> FieldChecks:
    c = fields[:, 2:].reshape(len(fields), 60)
    grid = geometry.electrolyte
    mass = c @ grid.capacity_m
    upper = geometry.maximum_mol_m3
    bounded = np.all(fields > 0) and np.all(fields[:, :2] < upper[None, :, None])
    shift = None
    if radial is not None:
        bounded = bounded and np.all(radial > 0) and np.all(radial < upper[None, :, None, None])
        shell = np.diff(np.linspace(0, 1, 7) ** 3)
        shift = np.max(abs((radial - base_radial[:, :, None, :]) @ shell))
    return FieldChecks(
        initial_mol_m3=np.max(abs(fields[0] - reference[0])),
        electrolyte_inventory_relative=np.max(
            abs(mass / (reference[0, 2:].ravel() @ grid.capacity_m) - 1)
        ),
        boundary_residual_mol_m3=np.max(abs(c @ boundary_rows(grid).T)),
        particle_average_shift_mol_m3=shift,
        in_bounds=bounded,
    )


def constrain(
    raw: np.ndarray,
    reference: np.ndarray,
    base_radial: np.ndarray,
    geometry: Geometry,
    options: FieldOptions,
) -> FieldResult:
    """Project electrolyte values and extend surface changes with zero shell integral."""
    if (
        raw.shape != reference.shape
        or raw.ndim != 3
        or raw.shape[1:] != (5, 20)
        or len(raw) == 0
        or base_radial.shape != (len(raw), 2, 6)
        or not all(np.isfinite(x).all() for x in (raw, reference, base_radial))
        or np.any(reference <= 0)
    ):
        raise ValueError("expected finite aligned time, five fields and six radial shells")
    before = _diagnose(raw, reference, geometry, None, base_radial)
    out = raw.astype(float, copy=True)
    grid = geometry.electrolyte
    c = out[:, 2:].reshape(len(out), 60)
    if options.enforce_boundaries:
        a = boundary_rows(grid)
        c -= (c @ a.T) @ np.linalg.pinv(a).T
    radial = None
    if options.conserve_lithium:
        # A uniform shift preserves all six homogeneous face constraints.
        weight = grid.capacity_m / grid.capacity_m.sum()
        c += (reference[0, 2:].ravel() @ weight - c @ weight)[:, None]
    out[:, 2:] = c.reshape(len(out), 3, 20)
    if options.restore_initial:
        out[0] = reference[0]
    limited = 0
    if options.conserve_lithium:
        # This is an inventory-preserving extension, not a learned radial solution.
        # Equal changes at the outer two centers preserve the surface gradient
        # and give the predicted change at the outer cell used by this SPMe.
        shell = np.diff(np.linspace(0, 1, 7) ** 3)
        lift = np.ones(6)
        lift[:4] = -shell[4:].sum() / shell[:4].sum()
        base = base_radial[:, :, None, :]
        delta = (out[:, :2] - reference[:, :2])[..., None] * lift
        if options.limit_solid:
            # Scale each entire radial perturbation, preserving its zero integral
            # and both endpoint gradients. Keep a small margin inside each bound.
            maximum = geometry.maximum_mol_m3[None, :, None, None]
            if np.any(base <= 0) or np.any(base >= maximum):
                raise ValueError("invalid SPMe particle reference")
            room = np.where(delta > 0, maximum - base, base)
            factor = np.min(
                np.divide(room, abs(delta), out=np.full_like(delta, np.inf), where=delta != 0),
                axis=-1,
            )
            limited = int(np.count_nonzero(factor <= 1))
            delta *= np.where(factor <= 1, 0.999 * factor, 1.0)[..., None]
            out[:, :2] = reference[:, :2] + delta[..., -1]
        radial = base + delta
    after = _diagnose(out, reference, geometry, radial, base_radial)
    if (
        not after.in_bounds
        or (options.restore_initial and after.initial_mol_m3 > options.tolerance)
        or (options.enforce_boundaries and after.boundary_residual_mol_m3 > options.tolerance)
        or (
            options.conserve_lithium
            and max(after.electrolyte_inventory_relative, after.particle_average_shift_mol_m3)
            > options.tolerance
        )
    ):
        raise ValueError(f"field checks failed {after}")
    return FieldResult(out, radial, limited, before, after)
