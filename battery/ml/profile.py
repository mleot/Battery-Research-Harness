"""Waveform regression on a single fixed current recipe, in pilot log coordinates."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field

from battery.domain.base import DomainModel
from battery.ml.datasets import MLDatasetManifest, Trajectories
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import Response


class ProfileSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    basis: Literal["quartic", "tanh"]
    log_bound: float = Field(default=0.25, gt=0, le=2)
    derivative_weight: float = Field(default=1.0, gt=0)
    seed: int = Field(default=73, strict=True, ge=0)


def correct_offset(response: Response, nominal_v: np.ndarray) -> Response:
    """Remove the nominal bias for this recipe without changing any derivatives."""
    predicted, _ = response(np.zeros(len(COORDINATES)))
    if nominal_v.shape != predicted.shape or not np.isfinite(nominal_v).all():
        raise ValueError("require an aligned finite reference voltage")
    offset = nominal_v - predicted

    def corrected(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v, j = response(q)
        return v + offset, j

    return corrected


def _features(x: np.ndarray, spec: ProfileSpec) -> tuple[np.ndarray, np.ndarray]:
    """Basis values and d(basis)/dx. Each feature uses one electrode's D and R."""
    if spec.basis == "tanh":
        # Shared frozen hidden layer. Remove its value and tangent at zero to
        # preserve the exact nominal voltage and the four reference derivatives.
        rng = np.random.default_rng(spec.seed)
        weights = rng.normal(0, 0.4, (24, 4))
        weights[:12, 1::2] = 0
        weights[12:, ::2] = 0
        bias = rng.uniform(-1, 1, len(weights))
        z = weights @ x
        base = np.tanh(bias)
        active = np.tanh(z + bias)
        return active - base - (1 - base**2) * z, (base**2 - active**2)[:, None] * weights

    # Two degree-4 bivariate polynomials excluding the constant and linear terms.
    powers = []
    for electrode in (0, 1):
        for degree in range(2, 5):
            for i in range(degree + 1):
                exponent = [0] * 4
                exponent[electrode] = i
                exponent[electrode + 2] = degree - i
                powers.append(exponent)
    exponents = np.asarray(powers)
    phi = np.prod(x**exponents, axis=1)
    # Form the derivative monomials directly so nominal zeros never cause division by zero.
    reduced = np.maximum(exponents[:, None, :] - np.eye(4, dtype=int), 0)
    return phi, exponents * np.prod(x**reduced, axis=2)


@dataclass(frozen=True)
class ProfileModel:
    simulation: SimulationSpec
    spec: ProfileSpec
    rows: tuple[int, ...]
    nominal_v: np.ndarray
    nominal_jacobian_v: np.ndarray
    coefficients_v: np.ndarray

    def response(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(q, dtype=float)
        bound = self.spec.log_bound
        if q.shape != (4,) or not np.isfinite(q).all() or np.any(np.abs(q) > bound):
            raise ValueError("expected four log ratios within the fit box")
        features, gradient = _features(q / bound, self.spec)
        voltage = self.nominal_v + self.nominal_jacobian_v @ q + features @ self.coefficients_v
        jac = self.nominal_jacobian_v + self.coefficients_v.T @ gradient / bound
        return voltage, jac


def fit_profile(
    data: Trajectories,
    manifest: MLDatasetManifest,
    simulation: SimulationSpec,
    nominal_v: np.ndarray,
    nominal_jacobian_v: np.ndarray,
    spec: ProfileSpec,
) -> ProfileModel:
    """Use only training rows at the exact simulation and parameter revision."""
    data.validate_manifest(manifest)
    if tuple(p.parameter_id for p in manifest.reference) != COORDINATES:
        raise ValueError("expected D_n, D_p, R_n, R_p in order")
    rows = tuple(
        i for i in manifest.split.train if manifest.simulations[data.program[i]] == simulation
    )
    if not rows:
        raise ValueError("no training rows for this profile")
    if (
        nominal_v.shape != data.time_s.shape
        or nominal_jacobian_v.shape != (len(nominal_v), 4)
        or not np.isfinite(nominal_v).all()
        or not np.isfinite(nominal_jacobian_v).all()
    ):
        raise ValueError("invalid nominal voltage or derivatives")
    bound = spec.log_bound
    weight = np.sqrt(spec.derivative_weight / 4)
    design = []
    targets = []
    for i in rows:
        q = data.q[i]
        if np.any(np.abs(q) > bound):
            raise ValueError("training sample outside log bounds")
        phi, gradient = _features(q / bound, spec)
        design.extend([phi[None, :], weight * gradient.T])
        targets.extend(
            [
                (data.voltage_v[i] - nominal_v - nominal_jacobian_v @ q)[None, :],
                weight * bound * (data.jacobian_v[i] - nominal_jacobian_v).T,
            ]
        )
    matrix = np.vstack(design)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, np.vstack(targets), rcond=1e-10)
    if rank != matrix.shape[1]:
        raise ValueError("insufficient independent training draws for this basis")
    return ProfileModel(
        simulation, spec, rows, nominal_v.copy(), nominal_jacobian_v.copy(), coefficients
    )
