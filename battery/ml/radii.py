"""Screen and estimate two particle radii at known particle diffusivities."""

from typing import Self

import numpy as np
from pydantic import model_validator

from battery.domain.base import DomainModel
from battery.ml.adaptive import Calibration, Engine, PredictionSpec, Uncertainty, predict
from battery.simulation.inference import ParameterFitResult, ParameterFitSpec, fit_parameters
from battery.simulation.models import ModelSpec, SimulationSpec
from battery.simulation.neural import Network
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import SensitivityResult, screen
from battery.simulation.solver import Simulator


class RadiusSpec(DomainModel):
    profile: PredictionSpec
    observations_v: tuple[float, ...]
    fit: ParameterFitSpec = ParameterFitSpec(starts=((0.0, 0.0), (-0.15, 0.15)), max_evaluations=16)

    @model_validator(mode="after")
    def validate_inputs(self) -> Self:
        p = self.profile
        if p.cell_calibration:
            raise ValueError("radius fitting requires an uncalibrated profile")
        if (
            p.mode not in ("spme", "dfn", "coupled", "solid")
            or p.include_fields
            or any(p.log_ratios[2:])
        ):
            raise ValueError(
                "select spme, dfn, coupled or solid, omit fields and leave radius ratios zero"
            )
        if len(self.observations_v) != len(p.time_s) or any(
            not 0 < v < 6 for v in self.observations_v
        ):
            raise ValueError("provide one positive cell voltage below 6 V per knot")
        if (
            len(self.fit.starts[0]) != 2
            or self.fit.log_bound > 0.25
            or len(self.fit.starts) * self.fit.max_evaluations > 64
        ):
            raise ValueError(
                "require two radius coordinates, log bound at most 0.25 and up to 64 evaluations"
            )
        return self


class RadiusResult(DomainModel):
    requested: Engine
    used: Engine
    fallback_reasons: tuple[str, ...] = ()
    uncertainty: Uncertainty | None = None
    all_parameters: SensitivityResult
    radii: SensitivityResult
    fit: ParameterFitResult | None


def _fit(spec: RadiusSpec, engine: Engine, members: tuple[Network, ...]) -> RadiusResult:
    p = spec.profile
    learned = engine in ("coupled", "solid")
    if learned and (len(members) != 3 or any(m.d.size != 8 for m in members)):
        raise ValueError("expected three reaction networks")
    sim = SimulationSpec(
        experiment=p.program(),
        initial_soc=p.initial_soc,
        model=ModelSpec(family="DFN" if engine == "dfn" else "SPMe"),
    )
    solvers = [
        Simulator(
            sim,
            COORDINATES,
            temperature_k=p.temperature_c + 273.15,
            neural_source=m,
            solid=engine == "solid",
            initial_step_s=1e-7 if engine == "dfn" else None,
        )
        for m in (members if learned else (None,))
    ]

    def evaluate(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        outputs = [s.response(q) for s in solvers]
        return np.mean([v for v, _ in outputs], axis=0), np.mean([j for _, j in outputs], axis=0)

    center = evaluate(np.array(p.log_ratios))
    full = screen(center[1], spec.fit.sensitivity)
    radii = screen(center[1][:, 2:], spec.fit.sensitivity)

    def response(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v, j = center if not x.any() else evaluate(np.asarray((*p.log_ratios[:2], *x)))
        return v, j[:, 2:]

    fit = None
    if not radii.diagnostics:
        fit = fit_parameters(
            response, np.asarray(spec.observations_v), solvers[0].reference[2:], spec.fit
        )
    return RadiusResult(requested=p.mode, used=engine, all_parameters=full, radii=radii, fit=fit)


def recover_radii(
    spec: RadiusSpec, members: tuple[Network, ...] = (), calibration: Calibration | None = None
) -> RadiusResult:
    """Keep the objective smooth. Reject a failed or uncertain optimum and refit in physics."""
    p = spec.profile
    if p.mode in ("spme", "dfn"):
        return _fit(spec, p.mode, ())
    reasons = tuple(f"outside_{axis}" for axis in p.outside())
    risk = None
    if not reasons:
        if calibration is None or not members:
            reasons = ("ensemble_unavailable",)
        else:
            try:
                candidate = _fit(spec, p.mode, members)
                if candidate.fit is None:
                    reasons = ("unresolved_radii",)
                elif not candidate.fit.estimates:
                    reasons = ("candidate_fit_failed",)
                else:
                    q = (*p.log_ratios[:2], *(e.log_ratio for e in candidate.fit.estimates))
                    decision = predict(p.model_copy(update={"log_ratios": q}), members, calibration)
                    risk = decision.uncertainty
                    reasons = decision.fallback_reasons
                    if not reasons:
                        return candidate.model_copy(update={"uncertainty": risk})
            except (ValueError, RuntimeError, FloatingPointError):
                reasons = ("candidate_failed",)
    return _fit(spec, p.fallback, ()).model_copy(
        update={"fallback_reasons": reasons, "uncertainty": risk}
    )


class RadiusPair(DomainModel):
    truth: tuple[float, float]
    spme: RadiusResult
    solid: RadiusResult


def compare_radii(pairs: tuple[RadiusPair, ...]) -> dict:
    """Pool paired absolute coordinate errors, accounting for every failed start."""
    if not pairs:
        raise ValueError("expected paired radius trials")
    retained = [
        p
        for p in pairs
        if p.spme.fit and p.spme.fit.estimates and p.solid.fit and p.solid.fit.estimates
    ]
    scores = {}
    for mode in ("spme", "solid"):
        runs = [getattr(p, mode) for p in pairs]
        errors = np.array(
            [
                [
                    abs(q - e.log_ratio)
                    for q, e in zip(p.truth, getattr(p, mode).fit.estimates, strict=True)
                ]
                for p in retained
            ]
        )
        scores[mode] = dict(
            failed_fits=sum(not r.fit or not r.fit.estimates for r in runs),
            failed_starts=sum(a.failure is not None for r in runs if r.fit for a in r.fit.attempts),
            bound_hits=sum(
                any(w.code == "at_bound" for w in r.fit.diagnostics) for r in runs if r.fit
            ),
            fallbacks=sum(bool(r.fallback_reasons) for r in runs),
            unresolved_four=sum(bool(r.all_parameters.diagnostics) for r in runs),
            median_absolute_log_error=float(np.median(errors)) if retained else None,
            by_radius=np.median(errors, axis=0).tolist() if retained else None,
        )
    a, b = scores["spme"], scores["solid"]
    passed = bool(
        len(retained) >= 8
        and a["median_absolute_log_error"] > 0
        and b["median_absolute_log_error"] <= 0.9 * a["median_absolute_log_error"]
        and b["failed_fits"] <= a["failed_fits"]
        and b["failed_starts"] <= a["failed_starts"]
    )
    return dict(paired=len(retained), passed=passed, **scores)
