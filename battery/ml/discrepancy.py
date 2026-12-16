"""Local DFN minus SPMe voltage corrections for a single fixed experiment."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from battery.domain.base import DomainModel
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.ml.recovery_metrics import ForwardError, MatchedScores
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import Response
from battery.simulation.solver import Simulator

Order = Literal["offset", "tangent", "quadratic"]
ORDERS: tuple[Order, ...] = ("offset", "tangent", "quadratic")
_N = len(COORDINATES)
_I, _J = np.triu_indices(_N)
_EYE = np.eye(_N)


@dataclass(frozen=True)
class Calibration:
    recipe: SimulationSpec
    nominal_v: np.ndarray
    nominal_j: np.ndarray
    q: np.ndarray | None = None
    delta_v: np.ndarray | None = None


def calibrate(
    spme: Simulator, dfn: Simulator, spec: DiscrepancySpec, *, quadratic: bool = False
) -> Calibration:
    """Only the difference at q=0 needs a sensitivity solve on each backend."""
    if (
        spme.coordinates != COORDINATES
        or dfn.coordinates != COORDINATES
        or spme.reference != dfn.reference
        or spme.spec.model != ModelSpec()
        or dfn.spec != spme.spec.model_copy(update={"model": ModelSpec(family="DFN")})
    ):
        raise ValueError("require matched Chen2020 SPMe and DFN solvers in pilot order")
    v0, j0 = spme.response(np.zeros(_N))
    v1, j1 = dfn.response(np.zeros(_N))
    if not quadratic:
        return Calibration(spme.spec, v1 - v0, j1 - j0)
    q = spec.parameters(calibration=True)
    differences = np.stack([dfn.solve(row).voltage_v - spme.solve(row).voltage_v for row in q])
    return Calibration(spme.spec, v1 - v0, j1 - j0, q, differences)


@dataclass(frozen=True)
class Correction:
    recipe: SimulationSpec
    log_bound: float
    offset_v: np.ndarray
    slope_v: np.ndarray
    weights_v: np.ndarray

    def delta(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return voltage difference and its exact derivative in unscaled log coordinates."""
        q = np.asarray(q, dtype=float)
        if q.shape != (_N,) or not np.isfinite(q).all() or np.any(abs(q) > self.log_bound):
            raise ValueError("expected four finite log ratios in calibration bounds")
        x = q / self.log_bound
        features = x[_I] * x[_J]
        gradient = (_EYE[_I] * x[_J, None] + _EYE[_J] * x[_I, None]) / self.log_bound
        return (
            self.offset_v + self.slope_v @ q + features @ self.weights_v,
            self.slope_v + self.weights_v.T @ gradient,
        )

    def bind(self, spme: Simulator) -> Response:
        if spme.spec != self.recipe or spme.coordinates != COORDINATES:
            raise ValueError("correction requires its original recipe and parameter order")

        def corrected(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dv, dj = self.delta(q)
            v, j = spme.response(q)
            return v + dv, j + dj

        return corrected


def fit_correction(data: Calibration, spec: DiscrepancySpec, order: Order) -> Correction:
    """Fit ten unique second-order terms without moving the nominal value or tangent."""
    n = len(data.recipe.experiment.time_s)
    if (
        order not in ORDERS
        or data.recipe.model != ModelSpec()
        or data.nominal_v.shape != (n,)
        or data.nominal_j.shape != (n, _N)
        or not np.isfinite(data.nominal_v).all()
        or not np.isfinite(data.nominal_j).all()
    ):
        raise ValueError("invalid correction order, nominal voltage or Jacobian")
    slope = np.zeros_like(data.nominal_j) if order == "offset" else data.nominal_j
    weights = np.zeros((len(_I), n))
    bound = spec.fit.log_bound
    if order == "quadratic":
        if (
            data.q is None
            or data.delta_v is None
            or not np.array_equal(data.q, spec.parameters(calibration=True))
            or data.delta_v.shape != (len(data.q), n)
            or not np.isfinite(data.delta_v).all()
        ):
            raise ValueError("calibration split or voltage alignment mismatch")
        x = data.q / bound
        residual = data.delta_v - data.nominal_v - data.q @ slope.T
        weights, _, rank, _ = np.linalg.lstsq(x[:, _I] * x[:, _J], residual, rcond=None)
        if rank != len(_I):
            raise ValueError("quadratic calibration is rank deficient")
    return Correction(data.recipe, bound, data.nominal_v, slope, weights)


class DiscrepancyError(ForwardError):
    fisher_relative_error: float


def prediction_error(
    v: np.ndarray, j: np.ndarray, target_v: np.ndarray, target_j: np.ndarray
) -> DiscrepancyError:
    if (
        v.ndim != 1
        or v.shape != target_v.shape
        or j.shape != (len(v), _N)
        or j.shape != target_j.shape
        or not np.linalg.norm(target_j)
    ):
        raise ValueError("expected aligned voltages and nonzero reference Jacobian")
    fisher = target_j.T @ target_j
    # A common inverse noise variance cancels in the relative Fisher error.
    return DiscrepancyError(
        voltage_rmse_v=np.sqrt(np.mean((v - target_v) ** 2)),
        jacobian_relative_error=np.linalg.norm(j - target_j) / np.linalg.norm(target_j),
        fisher_relative_error=np.linalg.norm(j.T @ j - fisher) / np.linalg.norm(fisher),
    )


def _passes(scores: MatchedScores, candidate: Order, baseline: str, spec: DiscrepancySpec) -> bool:
    a, b = scores.methods[baseline], scores.methods[candidate]
    return (
        scores.paired >= spec.minimum_pairs
        and a.median_absolute_log_error is not None
        and a.median_absolute_log_error > 0
        and b.median_absolute_log_error is not None
        and b.median_absolute_log_error <= (1 - spec.improvement) * a.median_absolute_log_error
        and b.failed_fits <= a.failed_fits
        and b.failed_starts <= a.failed_starts
        and b.bound_hits <= a.bound_hits
        and (baseline != "SPMe" or b.bound_hits < a.bound_hits)
    )


class Decision(DomainModel):
    eligible: tuple[Order, ...]
    selected: Order | None


def decide(pulse: MatchedScores, wave: MatchedScores, spec: DiscrepancySpec) -> Decision:
    """Evaluate noisy results from both recipes. Never pool away an adverse family."""
    profiles = (pulse, wave)
    if any(p.paired < spec.minimum_pairs for p in profiles):
        return Decision(eligible=(), selected=None)
    eligible = tuple(k for k in ORDERS if all(_passes(p, k, "SPMe", spec) for p in profiles))
    selected = None
    for k in eligible:
        if selected is None or all(_passes(p, k, selected, spec) for p in profiles):
            selected = k
    return Decision(eligible=eligible, selected=selected)
