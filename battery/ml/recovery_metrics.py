"""Matched local recovery comparisons. Keep optimization failures visible."""

from collections.abc import Sequence

import numpy as np

from battery.domain.base import DomainModel
from battery.ml.pilot import Recovery
from battery.simulation.sensitivities import Response


class ForwardError(DomainModel):
    voltage_rmse_v: float
    jacobian_relative_error: float


def forward_error(
    response: Response, q: np.ndarray, voltage_v: np.ndarray, jacobian_v: np.ndarray
) -> ForwardError:
    v, j = response(q)
    if v.shape != voltage_v.shape or j.shape != jacobian_v.shape or not np.linalg.norm(jacobian_v):
        raise ValueError("expected aligned trajectories with a nonzero Jacobian")
    return ForwardError(
        voltage_rmse_v=np.sqrt(np.mean((v - voltage_v) ** 2)),
        jacobian_relative_error=np.linalg.norm(j - jacobian_v) / np.linalg.norm(jacobian_v),
    )


class MethodScore(DomainModel):
    median_absolute_log_error: float | None
    median_by_coordinate: tuple[float, ...]
    bound_hits: int
    failed_fits: int
    failed_starts: int


class MatchedScores(DomainModel):
    observations: int
    paired: int
    methods: dict[str, MethodScore]


def score(rows: Sequence[Recovery]) -> MatchedScores:
    if not rows:
        return MatchedScores(observations=0, paired=0, methods={})
    methods = rows[0].fits.keys()
    if not methods or any(r.fits.keys() != methods for r in rows):
        raise ValueError("all observations require the same methods")
    paired = [r for r in rows if all(f.estimates for f in r.fits.values())]
    scores = {}
    for method in methods:
        errors = [r.errors(method) for r in paired]
        fits = [r.fits[method] for r in rows]
        scores[method] = MethodScore(
            median_absolute_log_error=np.median(errors) if errors else None,
            median_by_coordinate=np.median(errors, axis=0) if errors else (),
            bound_hits=sum(any(d.code == "at_bound" for d in f.diagnostics) for f in fits),
            failed_fits=sum(not f.estimates for f in fits),
            failed_starts=sum(a.failure is not None for f in fits for a in f.attempts),
        )
    return MatchedScores(observations=len(rows), paired=len(paired), methods=scores)


def meets_target(scores: MatchedScores, method: str, improvement: float) -> bool:
    if not scores.paired:
        return False
    baseline = scores.methods["B"]
    candidate = scores.methods[method]
    return bool(
        baseline.median_absolute_log_error
        and candidate.median_absolute_log_error is not None
        and candidate.median_absolute_log_error
        <= (1 - improvement) * baseline.median_absolute_log_error
        and candidate.bound_hits < baseline.bound_hits
        and candidate.failed_fits <= baseline.failed_fits
        and candidate.failed_starts <= baseline.failed_starts
    )


def choose_basis(profiles: Sequence[MatchedScores]) -> str:
    """Minimize worst-profile paired error, excluding candidates with additional failures."""
    if not profiles or any(not p.paired for p in profiles):
        raise ValueError("cannot select without paired evidence on every profile")
    candidates = [
        m
        for m in ("quartic", "tanh")
        if all(
            p.methods[m].failed_fits <= p.methods["B"].failed_fits
            and p.methods[m].failed_starts <= p.methods["B"].failed_starts
            for p in profiles
        )
    ]
    if not candidates:
        raise ValueError("no candidate meets the failure criterion")
    return min(
        candidates, key=lambda m: max(p.methods[m].median_absolute_log_error for p in profiles)
    )
