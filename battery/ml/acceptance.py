"""Explicit choices for re-scoring paired inverse fits without retraining."""

from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.ml.pilot import Recovery
from battery.ml.recovery_metrics import MatchedScores, score
from battery.simulation.sensitivities import SensitivitySpec, screen

Method = Literal["voltage", "spatial", "sensitivity", "joint", "tangent"]


class RecoveryChecks(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    candidate: Method = "joint"
    baseline: Method = "voltage"
    screen_truth: bool = True
    max_log_sd: float = Field(default=0.1, gt=0)
    improvement: float = Field(default=0.10, gt=0, lt=1)
    minimum_pairs: int = Field(default=8, ge=1, strict=True)
    no_extra_bounds: bool = False

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if self.candidate == self.baseline:
            raise ValueError("select distinct methods")
        return self


class Review(DomainModel):
    scores: MatchedScores
    excluded_rows: tuple[int, ...]
    passed: bool


def review(
    rows: list[Recovery], low_j: np.ndarray, high_j: np.ndarray, options: RecoveryChecks
) -> Review:
    if (
        not rows
        or len({r.row for r in rows}) != len(rows)
        or low_j.shape != high_j.shape
        or low_j.ndim != 3
        or low_j.shape[0] != len(rows)
        or low_j.shape[-1] != 4
    ):
        raise ValueError("expected matched trajectories and four log sensitivities")
    accepted = []
    excluded = []
    for r, low, high in zip(rows, low_j, high_j, strict=True):
        spec = SensitivitySpec(noise_sd_v=r.noise_sd_v, max_log_sd=options.max_log_sd)
        if options.screen_truth and any(screen(j, spec).unresolved_directions for j in (low, high)):
            excluded.append(r.row)
            continue
        pair = {k: r.fits[k] for k in (options.baseline, options.candidate)}
        accepted.append(r.model_copy(update={"fits": pair}))
    scores = score(accepted)
    passed = False
    if scores.paired >= options.minimum_pairs:
        ref, candidate = (scores.methods[k] for k in (options.baseline, options.candidate))
        passed = bool(
            ref.median_absolute_log_error
            and candidate.median_absolute_log_error is not None
            and candidate.median_absolute_log_error
            <= (1 - options.improvement) * ref.median_absolute_log_error
            and candidate.failed_fits <= ref.failed_fits
            and candidate.failed_starts <= ref.failed_starts
            and (not options.no_extra_bounds or candidate.bound_hits <= ref.bound_hits)
        )
    return Review(scores=scores, excluded_rows=tuple(excluded), passed=passed)
