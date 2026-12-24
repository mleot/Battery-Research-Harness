"""Matched primary decisions and secondary diagnostics for the joint study."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from battery.domain.base import DomainModel
from battery.ml.joint_design import SPATIAL, JointStudy, spatial
from battery.ml.joint_network import ARMS, JointResidual
from battery.ml.pilot import Recovery
from battery.ml.recovery_metrics import MatchedScores, score
from battery.ml.state_design import FIELDS, features
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import screen
from battery.simulation.solver import Simulator

METHODS = (*ARMS, "tangent")


class FamilyScore(DomainModel):
    supported: MatchedScores
    all_rows: MatchedScores
    excluded: tuple[int, ...]
    passes_inverse: dict[str, bool]
    passes_fields: bool
    voltage_rmse_mv: dict[str, float]
    region_rmse_mol_m3: dict[str, tuple[float, ...]]
    jacobian_relative_error: dict[str, float]


def gain(scores: MatchedScores, reference: str, spec: JointStudy) -> bool:
    if scores.paired < spec.minimum_pairs:
        return False
    a, b = scores.methods[reference], scores.methods["joint"]
    return bool(
        a.median_absolute_log_error
        and b.median_absolute_log_error is not None
        and b.median_absolute_log_error <= (1 - spec.improvement) * a.median_absolute_log_error
        and b.failed_fits <= a.failed_fits
        and b.failed_starts <= a.failed_starts
    )


def region_errors(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    if (
        predicted.shape != target.shape
        or target.ndim != 4
        or target.shape[-2:] != (len(SPATIAL), 20)
        or not np.isfinite(predicted).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("require aligned, finite concentration profiles")
    return np.median(np.mean((predicted - target) ** 2, axis=(1, 3)) ** 0.5, axis=0)


@torch.no_grad()
def predict(
    models: dict[str, tuple[JointResidual, ...]], x: np.ndarray, low_mol_m3: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Predict both outputs from SPMe alone, at the supplied parameters."""
    inputs = torch.as_tensor(x, dtype=torch.float64)
    spatial = {"SPMe": low_mol_m3}
    voltage = {}
    for arm, group in models.items():
        if not group or any(m.arm != arm for m in group):
            raise ValueError("require homogeneous ensembles")
        voltage[arm] = (
            x[..., 11]
            + 0.001 * torch.stack([m.double().cpu().eval()(inputs) for m in group]).mean(0).numpy()
        )
        if arm in ("joint", "spatial"):
            base = torch.as_tensor(low_mol_m3, dtype=torch.float64)
            spatial[arm] = torch.stack([m.reconstruct(inputs, base) for m in group]).mean(0).numpy()
    return voltage, spatial


def summarize(
    rows: Sequence[Recovery],
    spec: JointStudy,
    *,
    target_v: np.ndarray,
    voltages: dict[str, np.ndarray],
    high_j: np.ndarray,
    low_j: np.ndarray,
    jacobians: dict[str, np.ndarray],
    high_mol_m3: np.ndarray,
    fields: dict[str, np.ndarray],
) -> FamilyScore:
    if (
        len(rows) != 2 * spec.test_draws
        or len({r.row for r in rows}) != len(rows)
        or any(set(r.fits) != set(METHODS) for r in rows)
        or set(voltages) != set(METHODS)
        or set(jacobians) != set(METHODS)
        or set(fields) != {"SPMe", "joint", "spatial"}
        or target_v.ndim != 2
        or target_v.shape[0] != len(rows)
        or high_mol_m3.shape[:2] != target_v.shape
        or any(v.shape != target_v.shape for v in voltages.values())
        or any(j.shape != (*target_v.shape, 4) for j in (high_j, low_j, *jacobians.values()))
    ):
        raise ValueError("incomplete paired study")
    excluded = tuple(
        r.row
        for r, a, b in zip(rows, low_j, high_j, strict=True)
        if any(screen(j, spec.fit.sensitivity).unresolved_directions for j in (a, b))
    )
    supported = score([r for r in rows if r.row not in excluded])
    spatial = {k: region_errors(v, high_mol_m3) for k, v in fields.items()}
    return FamilyScore(
        supported=supported,
        all_rows=score(rows),
        excluded=excluded,
        passes_inverse={k: gain(supported, k, spec) for k in METHODS if k != "joint"},
        passes_fields=bool(
            np.all(
                (spatial["SPMe"] > 0)
                & (spatial["joint"] <= (1 - spec.improvement) * spatial["SPMe"])
            )
        ),
        voltage_rmse_mv={
            k: 1000 * np.median(np.mean((v - target_v) ** 2, axis=1) ** 0.5)
            for k, v in voltages.items()
        },
        region_rmse_mol_m3=spatial,
        jacobian_relative_error={
            k: np.median(
                np.linalg.norm(j - high_j, axis=(1, 2)) / np.linalg.norm(high_j, axis=(1, 2))
            )
            for k, j in jacobians.items()
        },
    )


@dataclass(frozen=True)
class Reconstruction:
    voltage_v: np.ndarray
    spme_mol_m3: np.ndarray
    corrected_mol_m3: np.ndarray


def reconstruct(
    recipe: SimulationSpec, q: np.ndarray, ensemble: tuple[JointResidual, ...]
) -> Reconstruction:
    """Predict five profiles from one SPMe solve, without DFN inputs or state feedback."""
    if (
        recipe != SimulationSpec(experiment=recipe.experiment)
        or not ensemble
        or ensemble[0].arm not in ("joint", "spatial")
        or q.shape != (4,)
        or np.any(abs(q) > JointStudy().fit.log_bound)
    ):
        raise ValueError(
            "require the training chemistry, SOC, four in-range log ratios and a supervised head"
        )
    low = Simulator(
        recipe.model_copy(update={"requested_fields": ("Voltage [V]", *FIELDS, *SPATIAL)}),
        COORDINATES,
    )
    trace = low.solve(q)
    arm = ensemble[0].arm
    voltage, profiles = predict(
        {arm: ensemble}, features(recipe.experiment, trace, q), spatial(trace)
    )
    return Reconstruction(voltage[arm], profiles["SPMe"], profiles[arm])
