"""Paired decisions for held-out families, with separate forward and inverse endpoints."""

from collections.abc import Sequence

import numpy as np

from battery.domain.base import DomainModel
from battery.ml.pilot import Recovery
from battery.ml.recovery_metrics import MatchedScores, score
from battery.ml.state_design import StateStudy

METHODS = ("raw", "masked", "state", "tangent")


class StateScore(DomainModel):
    median_rmse_mv: dict[str, float]
    excluded_rows: tuple[int, ...]
    supported: MatchedScores
    all_rows: MatchedScores
    forward_pass: bool
    inverse_pass: bool
    beats_tangent_inverse: bool


def inverse_gain(scores: MatchedScores, baseline: str, spec: StateStudy) -> bool:
    if scores.paired < spec.minimum_pairs:
        return False
    a, b = scores.methods[baseline], scores.methods["state"]
    return bool(
        a.median_absolute_log_error
        and b.median_absolute_log_error is not None
        and b.median_absolute_log_error <= (1 - spec.improvement) * a.median_absolute_log_error
        and b.failed_fits <= a.failed_fits
        and b.failed_starts <= a.failed_starts
    )


def summarize_family(
    rows: Sequence[Recovery],
    supported: Sequence[bool],
    target_v: np.ndarray,
    predictions_v: dict[str, np.ndarray],
    spec: StateStudy,
) -> StateScore:
    if (
        len(rows) != len(supported)
        or len(rows) != spec.test_draws * 2
        or len({r.row for r in rows}) != len(rows)
        or any(set(r.fits) != set(METHODS) for r in rows)
        or set(predictions_v) != set(METHODS)
        or target_v.ndim != 2
        or target_v.shape[0] != len(rows)
        or any(p.shape != target_v.shape for p in predictions_v.values())
    ):
        raise ValueError("incomplete paired family")
    selected = score([r for r, ok in zip(rows, supported, strict=True) if ok])
    errors = {
        k: float(1000 * np.median(np.sqrt(np.mean((v - target_v) ** 2, axis=1))))
        for k, v in predictions_v.items()
    }
    controls = ("raw", "masked")
    return StateScore(
        median_rmse_mv=errors,
        excluded_rows=tuple(r.row for r, ok in zip(rows, supported, strict=True) if not ok),
        supported=selected,
        all_rows=score(rows),
        forward_pass=all(
            errors[k] > 0 and errors["state"] <= (1 - spec.improvement) * errors[k]
            for k in controls
        ),
        inverse_pass=all(inverse_gain(selected, k, spec) for k in controls),
        beats_tangent_inverse=inverse_gain(selected, "tangent", spec),
    )


class NoiseDiagnostic(DomainModel):
    noise_draws: int
    state_win_fraction: float
    state_gate_fraction: float
    clean_medians: dict[str, float]
    noisy_medians: dict[str, float]
    paired_change_quantiles: tuple[float, float, float]


def noise_diagnostic(
    target_v: np.ndarray,
    predictions_v: dict[str, np.ndarray],
    jacobians_v: dict[str, np.ndarray],
    noise_v: np.ndarray,
    spec: StateStudy,
) -> NoiseDiagnostic:
    """Post hoc local, unconstrained parameter shifts at known synthetic truth.

    Rows are trajectories, columns are times. Noise has a final replicate axis.
    """
    if (
        target_v.ndim != 2
        or noise_v.ndim != 3
        or target_v.shape != noise_v.shape[:2]
        or not noise_v.shape[2]
        or not np.isfinite(noise_v).all()
    ):
        raise ValueError("expected paired noise by trajectory, time and replicate")
    clean = {}
    noisy = {}
    for arm in ("masked", "state"):
        j = jacobians_v[arm]
        if (
            j.shape != (*target_v.shape, 4)
            or predictions_v[arm].shape != target_v.shape
            or np.any(np.linalg.matrix_rank(j) < 4)
        ):
            raise ValueError("require full rank and aligned predictions")
        inv = np.linalg.pinv(j)
        bias = inv @ (target_v - predictions_v[arm])[..., None]
        clean[arm] = float(np.median(abs(bias)))
        noisy[arm] = np.median(abs(bias + inv @ noise_v), axis=(0, 1))
    if np.any(noisy["masked"] <= 0):
        raise ValueError("zero baseline error")
    change = noisy["state"] / noisy["masked"] - 1
    return NoiseDiagnostic(
        noise_draws=noise_v.shape[2],
        state_win_fraction=np.mean(change < 0),
        state_gate_fraction=np.mean(change <= -spec.improvement),
        clean_medians=clean,
        noisy_medians={k: np.median(v) for k, v in noisy.items()},
        paired_change_quantiles=np.quantile(change, [0.05, 0.5, 0.95]),
    )
