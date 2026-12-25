"""Validation-only transport selection and independent trajectory-level calibration."""

from typing import Literal, get_args

import numpy as np
from pydantic import Field

from battery.domain.base import DomainModel
from battery.ml.adaptive import TRANSPORT, Calibration, Transport
from battery.ml.spme_dynamics import TIMES

Objective = Literal["balanced", "voltage", "electrolyte"]
OBJECTIVES = get_args(Objective)
BUDGET_MV = 0.15
TARGET = 0.90
SOCS = (0.40, 0.55, 0.70)
TEMPERATURES_C = (15, 25, 35)
PEAK_A = (1.0, 4.0)


def support_rejection(
    current_a: np.ndarray, initial_soc: float, temperature_c: float
) -> str | None:
    """Screen obvious shifts from the calibration generator on all 121 samples.

    Zero arithmetic mean is a property of the sampled drives. This does not impose
    zero integrated charge because linear interpolation halves endpoint weights.
    """
    if current_a.shape != TIMES.shape or not np.isfinite(current_a).all():
        raise ValueError("expected dense current on the 600 s calibration grid")
    if initial_soc not in SOCS:
        return "outside_calibration_soc"
    if temperature_c not in TEMPERATURES_C:
        return "outside_calibration_temperature"
    if not PEAK_A[0] <= np.max(abs(current_a)) <= PEAK_A[1]:
        return "outside_calibration_peak"
    if abs(current_a.mean()) > 1e-6:
        return "outside_calibration_mean"
    return None


class Errors(DomainModel):
    voltage_rmse_mv: float = Field(ge=0)
    salt_rmse_mol_m3: float = Field(ge=0)


class Policy(DomainModel):
    """Frozen selection and one independently calibrated gate per selected mode."""

    version: Literal["1.0"] = "1.0"
    weights_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    validation_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    calibration_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    validation: dict[Transport, Errors]
    selected: dict[Objective, Transport]
    gates: dict[Transport, Calibration]


def select(validation: dict[Transport, Errors]) -> dict[Objective, Transport]:
    """Minimize validation errors with stable ties in transport declaration order."""
    if set(validation) != set(TRANSPORT):
        raise ValueError("validation must include all transport ensembles")
    # Reference scales put 0.1 mV and 3 mol/m³ on equal footing.
    costs = {
        mode: (e.voltage_rmse_mv / 0.1, e.salt_rmse_mol_m3 / 3) for mode, e in validation.items()
    }
    return {
        "balanced": min(TRANSPORT, key=lambda k: np.hypot(*costs[k])),
        "voltage": min(TRANSPORT, key=lambda k: costs[k]),
        "electrolyte": min(TRANSPORT, key=lambda k: costs[k][::-1]),
    }


def conformal_gate(spread_mv: np.ndarray, rmse_mv: np.ndarray) -> Calibration:
    """One-sided split conformal score = trajectory voltage RMSE minus RMS spread.

    Each row must be a new independent trajectory evaluated by a frozen ensemble.
    The finite-sample rank targets marginal coverage before any rejection.
    """
    if (
        spread_mv.ndim != 1
        or rmse_mv.shape != spread_mv.shape
        or any(not np.isfinite(x).all() or np.any(x < 0) for x in (spread_mv, rmse_mv))
    ):
        raise ValueError("expected aligned finite nonnegative calibration metrics")
    n = len(spread_mv)
    rank = int(np.ceil(TARGET * (n + 1)))
    if rank > n:
        raise ValueError("need at least nine independent calibration profiles")
    offset = np.sort(rmse_mv - spread_mv)[rank - 1]
    return Calibration(
        count=n,
        spread_limit_mv=np.quantile(spread_mv, TARGET, method="higher"),
        offset_mv=max(0.0, float(offset)),
    )


def summarize(
    spread_mv: np.ndarray,
    rmse_mv: np.ndarray,
    gate: Calibration,
    apply_budget: bool,
    supported: np.ndarray | None = None,
) -> dict:
    """Report marginal coverage separately from acceptance and conditional errors."""
    if (
        spread_mv.ndim != 1
        or not len(spread_mv)
        or spread_mv.shape != rmse_mv.shape
        or any(not np.isfinite(x).all() or np.any(x < 0) for x in (spread_mv, rmse_mv))
    ):
        raise ValueError("expected aligned nonnegative scores")
    indicator = spread_mv + gate.offset_mv
    accepted = spread_mv <= gate.spread_limit_mv
    if apply_budget:
        accepted &= indicator <= BUDGET_MV
    if supported is not None:
        if supported.shape != accepted.shape or supported.dtype != np.bool_:
            raise ValueError("expected a Boolean support flag per trajectory")
        accepted &= supported
    kept = rmse_mv[accepted]
    covered = rmse_mv <= indicator
    return dict(
        profiles=len(accepted),
        unsupported=int((~supported).sum()) if supported is not None else None,
        accepted=int(accepted.sum()),
        rejected=int((~accepted).sum()),
        acceptance=float(accepted.mean()),
        coverage=float(covered.mean()),
        missed_indicator=int((~covered).sum()),
        accepted_coverage=float(covered[accepted].mean()) if kept.size else None,
        accepted_missed_indicator=int((~covered & accepted).sum()),
        raw_over_budget=int((rmse_mv > BUDGET_MV).sum()),
        accepted_over_budget=int((kept > BUDGET_MV).sum()),
        accepted_rmse_mv=float(np.sqrt(np.mean(kept**2))) if kept.size else None,
        accepted_worst_rmse_mv=float(kept.max()) if kept.size else None,
    )
