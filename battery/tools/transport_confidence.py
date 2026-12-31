"""Opt-in calibrated transport prediction for the SDK, MCP and HTTP adapters."""

from hashlib import sha256
from importlib.resources import files
from typing import Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.diagnostics import AnalysisWarning
from battery.ml.adaptive import (
    TRANSPORT_ENVELOPE,
    Engine,
    Physics,
    Prediction,
    PredictionSpec,
    Transport,
    predict,
)
from battery.ml.spme_dynamics import TIMES
from battery.ml.transport_confidence import (
    BUDGET_MV,
    TARGET,
    Objective,
    Policy,
    select,
    support_rejection,
)
from battery.tools.citations import attributed
from battery.tools.ensemble import TRANSPORT_SHA256, load_transport
from battery.tools.model_provenance import model_provenance
from battery.tools.schemas import AnalysisToolResult, ToolRequest

POLICY_SHA256 = "a8c8aca7f58bf55ab6a70658edf08101a833ba6cb2e5a6552d681669cc8f14d2"


class ConfidenceRequest(ToolRequest):
    """Nominal Chen2020 profile. The selected ensemble is fixed before serving."""

    time_s: tuple[float, ...] = Field(
        min_length=2,
        max_length=512,
        description="Seconds from zero. Confidence requires a 600 s horizon and knots on the 5 s grid.",
    )
    current_a: tuple[float, ...] = Field(
        min_length=2,
        max_length=512,
        description="Charging positive. Learned drives require 1–4 A absolute peak and zero sample mean (±1 µA) after linear interpolation onto the 5 s grid.",
    )
    initial_soc: float = Field(
        gt=0, lt=1, description="Initial fraction. Learned at 0.40, 0.55 or 0.70."
    )
    temperature_c: float = Field(
        default=25, ge=-20, le=60, description="Isothermal °C. Learned at 15, 25 or 35."
    )
    objective: Objective = Field(
        default="balanced",
        description="Frozen validation choice. The error budget always concerns voltage only.",
    )
    error_budget_mv: float = Field(
        default=BUDGET_MV,
        ge=0,
        description="Maximum allowed synthetic 5 s grid voltage RMSE indicator in mV.",
    )
    max_spread_mv: float | None = Field(
        default=None, ge=0, description="Optionally tighten the voltage disagreement limit."
    )
    include_fields: bool = False
    fallback: Physics = Field(default="spme", description="Solver for the entire rejected drive.")

    def profile(self, mode: Engine) -> PredictionSpec:
        return PredictionSpec(mode=mode, **self.model_dump(exclude={"objective"}))

    @model_validator(mode="after")
    def _check(self) -> Self:
        self.profile(self.fallback)
        return self


EXAMPLE = ConfidenceRequest(
    time_s=(0, 5, 100, 105, 300, 305, 400, 405, 600),
    current_a=(0, -1.5, -1.5, 0, 0, 1.5, 1.5, 0, 0),
    initial_soc=0.55,
)


class ConfidenceResult(AnalysisToolResult):
    prediction: Prediction | None = None
    selected: Transport | None = None
    policy_sha256: str | None = None
    weights_sha256: str | None = None
    target_coverage: float = TARGET
    scope: str = (
        "Marginal 600 s voltage RMSE on exchangeable synthetic SPMe switching drives and chirps "
        "sampled every 5 s. "
        "No conditional coverage promise after filtering or for individual voltages, salt, "
        "measured cells or physics fallback."
    )


def load_policy() -> Policy:
    data = files("battery.tools").joinpath("transport-confidence.json").read_bytes()
    if sha256(data).hexdigest() != POLICY_SHA256:
        raise ValueError("unexpected transport policy")
    policy = Policy.model_validate_json(data)
    if (
        policy.weights_sha256 != TRANSPORT_SHA256
        or policy.selected != select(policy.validation)
        or set(policy.gates) != set(policy.selected.values())
        or policy.calibration_sha256 == policy.validation_sha256
    ):
        raise ValueError("inconsistent transport policy")
    return policy


def predict_confident(
    request: ConfidenceRequest, *, code_revision: str = "0.1.0"
) -> ConfidenceResult:
    """Apply the frozen task choice and restart with physics on any rejection."""
    provenance = model_provenance(request, "predict_confident", code_revision)
    selected = policy_digest = digest = None
    members = ()
    gate = None
    cause = None
    try:
        policy = load_policy()
        policy_digest = POLICY_SHA256
        selected = policy.selected[request.objective]
        gate = policy.gates[selected]
    except (OSError, ValueError, KeyError):
        cause = "policy_unavailable"
    spec = request.profile(selected or request.fallback)
    if selected and not spec.outside():
        if spec.time_s[-1] != TRANSPORT_ENVELOPE.horizon_s:
            cause = "outside_calibration_horizon"
        else:
            cause = support_rejection(
                np.interp(TIMES, spec.time_s, spec.current_a),
                spec.starting_soc(),
                spec.temperature_c,
            )
        if not cause:
            try:
                members, _, digest = load_transport(selected)
            except (OSError, ValueError, KeyError):
                cause = "ensemble_unavailable"
    metadata = dict(
        provenance=provenance, selected=selected, policy_sha256=policy_digest, weights_sha256=digest
    )
    try:
        if cause:
            exact = predict(request.profile(request.fallback))
            result = exact.model_copy(update=dict(requested=spec.mode, fallback_reasons=(cause,)))
        else:
            result = predict(spec, members, gate)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return ConfidenceResult(
            **metadata,
            status="not_applicable",
            diagnostics=(
                AnalysisWarning(code="physics_failed", severity="error", message=str(exc)),
            ),
        )
    warnings = tuple(
        AnalysisWarning(
            code=reason,
            severity="warning",
            message=f"Used {result.used} on the entire profile due to {reason.replace('_', ' ')}.",
        )
        for reason in result.fallback_reasons
    )
    metadata["provenance"] = attributed(
        provenance, "transport-confidence" if not result.fallback_reasons else "chen2020"
    )
    return ConfidenceResult(
        **metadata,
        status="partial" if warnings else "success",
        prediction=result,
        diagnostics=warnings,
    )
