"""Typed prediction SDK shared with the HTTP and MCP adapters."""

import json
from importlib.resources import files
from typing import Self

from pydantic import Field, JsonValue, model_validator

from battery.domain.diagnostics import AnalysisWarning
from battery.domain.provenance import canonical_config_sha256
from battery.ml.adaptive import (
    ENVELOPE,
    TRANSPORT,
    TRANSPORT_ENVELOPE,
    Calibration,
    Engine,
    Envelope,
    Learned,
    Members,
    Prediction,
    PredictionSpec,
    Transport,
    TransportEnvelope,
    predict,
)
from battery.ml.radii import RadiusResult, RadiusSpec, recover_radii
from battery.ml.replay import VoltageSamples, VoltageScore, score_voltage
from battery.simulation.calibration import CalibrationSpec, CellCurve, Discharge, calibrate
from battery.tools.citations import attributed
from battery.tools.ensemble import load_ensemble, load_transport
from battery.tools.measured import EXAMPLE as MEASURED_EXAMPLE
from battery.tools.measured import MeasuredRequest
from battery.tools.model_provenance import model_provenance
from battery.tools.schemas import AnalysisToolResult, ToolRequest, ToolResult
from battery.tools.transport_confidence import EXAMPLE as CONFIDENCE_EXAMPLE
from battery.tools.transport_confidence import ConfidenceRequest


class PredictionRequest(PredictionSpec, ToolRequest):
    """One Chen2020 current profile. Use describe_predictor for the learned envelope."""


EXAMPLE = PredictionRequest(
    mode="corrected", initial_soc=0.4, current_a=(0.0,) + (-1.0,) * 60 + (0.0,) * 20
)


TRANSPORT_EXAMPLE = PredictionRequest(
    mode="spme_hybrid",
    initial_soc=0.55,
    time_s=(0, 5, 200, 205, 350, 355, 600),
    current_a=(0, -1.5, -1.5, 1.0, 1.0, 0.0, 0.0),
)


class PredictionResult(AnalysisToolResult):
    prediction: Prediction | None = None
    weights_sha256: str | None = None


class ModelCard(ToolResult):
    modes: dict[Engine, str]
    envelope: Envelope
    current_convention: str = "charging_positive"
    limitations: str
    example: PredictionRequest
    calibrated_example: PredictionRequest
    synthetic_examples: dict[str, dict[str, JsonValue]]
    transport_envelope: TransportEnvelope = TRANSPORT_ENVELOPE
    confidence_example: ConfidenceRequest = CONFIDENCE_EXAMPLE
    measured_example: MeasuredRequest = MEASURED_EXAMPLE
    transport_example: PredictionRequest
    transport_weights_sha256: str | None = None
    calibration: dict[Learned | Transport, Calibration] = Field(default_factory=dict)
    weights_sha256: str | None = None


def synthetic_examples() -> dict[str, dict[str, JsonValue]]:
    root = files("battery.tools").joinpath("examples")
    return {
        name: json.loads(root.joinpath(path).read_text())
        for name, path in (("fit_particle_radii", "fit-radii.json"), ("replay_cell", "replay.json"))
    }


def calibrated_example() -> PredictionRequest:
    """Packaged LG M50 example with the frozen cell 02 curve."""
    return PredictionRequest.model_validate_json(
        files("battery.tools").joinpath("examples/calibrated.json").read_bytes()
    )


def describe_predictor() -> ModelCard:
    """Return installed modes, calibration, limitations and a ready-to-run request."""
    modes = {
        "spme": "Single particle model with electrolyte (default)",
        "dfn": "Doyle-Fuller-Newman model",
    }
    calibration = {}
    digest = None
    for mode, description in (
        ("corrected", "SPMe with residual voltage and constrained concentration corrections"),
        ("solid", "Learned reaction redistribution driving electrolyte and local solid diffusion"),
        ("coupled", "SPMe with a neural reaction distribution inside the electrolyte equation"),
    ):
        try:
            manifest, _ = load_ensemble(mode)
        except (OSError, ValueError, KeyError):
            continue
        digest = manifest.weights_sha256
        modes[mode] = description
        calibration[mode] = manifest.calibration[mode]
    transport_digest = None
    for mode, description in (
        ("spme_physics", "Nonlinear electrolyte operator trained on the salt balance"),
        ("spme_data", "Electrolyte and voltage supervision on 64 SPMe profiles"),
        ("spme_hybrid", "Combined nonlinear salt balance and supervised SPMe operator"),
    ):
        try:
            _, gate, transport_digest = load_transport(mode)
        except (OSError, ValueError, KeyError):
            continue
        modes[mode] = description
        calibration[mode] = gate
    return ModelCard(
        transport_weights_sha256=transport_digest,
        transport_example=TRANSPORT_EXAMPLE,
        modes=modes,
        calibration=calibration,
        weights_sha256=digest,
        envelope=ENVELOPE,
        calibrated_example=calibrated_example(),
        synthetic_examples=synthetic_examples(),
        limitations=(
            "Research only. Use transport_envelope for spme_* operators and envelope for "
            "corrected, coupled and solid. The measured calibration supports constant LG M50 "
            "discharges near 25 °C in direct spme mode. Voltage error indicators describe "
            "synthetic comparisons only. On measured Faraday windows corrected, coupled "
            "and solid exceeded their indicators. Use replay_cell to check local errors."
        ),
        example=EXAMPLE if "corrected" in modes else EXAMPLE.model_copy(update={"mode": "spme"}),
    )


def _ensemble(
    request: PredictionSpec,
) -> tuple[Members, Calibration | None, str | None]:
    """Only fetch weights inside the learned domain. Missing data triggers physics."""
    if request.mode in TRANSPORT and not request.outside():
        try:
            return load_transport(request.mode)
        except (OSError, ValueError, KeyError):
            return (), None, None
    if request.mode in ("corrected", "coupled", "solid") and not request.outside():
        try:
            manifest, members = load_ensemble(request.mode)
            return members, manifest.calibration[request.mode], manifest.weights_sha256
        except (OSError, ValueError, KeyError):
            pass
    return (), None, None


def predict_cell(request: PredictionRequest, *, code_revision: str = "0.1.0") -> PredictionResult:
    """Execute a guarded trajectory with provenance and explicit fallback diagnostics."""
    provenance = model_provenance(request, "predict_cell", code_revision)
    members, calibration, digest = _ensemble(request)
    try:
        prediction = predict(request, members, calibration)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return PredictionResult(
            status="not_applicable",
            provenance=provenance,
            weights_sha256=digest,
            diagnostics=(
                AnalysisWarning(
                    code="calibrated_prediction_failed"
                    if request.cell_calibration
                    else "physics_failed",
                    severity="error",
                    message=str(exc),
                ),
            ),
        )
    diagnostics = tuple(
        AnalysisWarning(
            code=reason,
            severity="warning",
            message=f"Used {prediction.used} for the entire trajectory because of {reason.replace('_', ' ')}.",
        )
        for reason in prediction.fallback_reasons
    )
    applied = prediction.applied_calibration
    if applied and applied.rate_extrapolated:
        diagnostics += (
            AnalysisWarning(
                code="rate_extrapolation",
                severity="warning",
                message="Current outside fitted discharge rates. Effective resistance may change with rate.",
            ),
        )
    if applied and applied.full_voltage_clamped:
        diagnostics += (
            AnalysisWarning(
                code="rest_voltage_clamped",
                severity="info",
                message="Rested voltage slightly exceeded the fitted endpoint. Initial SOC was capped at full charge.",
            ),
        )
    calibration = request.cell_calibration
    method = "chen2020"
    if applied and calibration:
        packaged = calibrated_example().cell_calibration
        if packaged and calibration.curve == packaged.curve:
            method = "m50-calibration"
    return PredictionResult(
        status="partial" if diagnostics else "success",
        prediction=prediction,
        weights_sha256=digest,
        diagnostics=diagnostics,
        provenance=attributed(provenance, method),
    )


class ReplayRequest(ToolRequest):
    profile: PredictionSpec = Field(
        description="Charging-positive simulation profile, with a known initial SOC."
    )
    samples: VoltageSamples = Field(
        description="Measured samples in the same time origin. Predictions are interpolated to these times."
    )
    source_sha256: str | None = Field(
        default=None,
        pattern="^[a-f0-9]{64}$",
        description="Optional caller-supplied measurement digest.",
    )

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if self.samples.time_s[-1] > self.profile.time_s[-1]:
            raise ValueError("samples must lie inside the profile")
        return self


class ReplayResult(AnalysisToolResult):
    prediction: Prediction | None = None
    score: VoltageScore | None = None
    weights_sha256: str | None = None


def replay_cell(request: ReplayRequest, *, code_revision: str = "0.1.0") -> ReplayResult:
    """Compare one prediction to explicit measurements without fitting them."""
    r = predict_cell(
        PredictionRequest.model_validate(request.profile.model_dump()), code_revision=code_revision
    )
    score = None
    if r.prediction:
        score = score_voltage(request.samples, r.prediction.time_s, r.prediction.voltage_v)
    diagnostics = r.diagnostics
    if (
        r.prediction
        and r.prediction.uncertainty
        and not r.prediction.fallback_reasons
        and score.rmse_mv > r.prediction.uncertainty.error_indicator_mv
    ):
        diagnostics += (
            AnalysisWarning(
                code="indicator_exceeded",
                severity="warning",
                message="Observed RMSE exceeds the synthetic voltage indicator. Check cell parameters and initial conditions before relying on this prediction.",
            ),
        )
    return ReplayResult(
        status="partial" if score and diagnostics else r.status,
        prediction=r.prediction,
        score=score,
        diagnostics=diagnostics,
        weights_sha256=r.weights_sha256,
        provenance=model_provenance(request, "replay_cell", code_revision).model_copy(
            update={"citations": r.provenance.citations}
        ),
    )


class RadiusRequest(RadiusSpec, ToolRequest):
    """Fit R_n and R_p with fixed D_n and D_p. Supply voltage on the exact recipe grid."""


class RadiusFitResult(AnalysisToolResult):
    recovery: RadiusResult | None = None
    weights_sha256: str | None = None


def fit_particle_radii(request: RadiusRequest, *, code_revision: str = "0.1.0") -> RadiusFitResult:
    provenance = model_provenance(request, "fit_particle_radii", code_revision)
    members, gate, digest = _ensemble(request.profile)
    try:
        recovery = recover_radii(request, members, gate)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return RadiusFitResult(
            status="not_applicable",
            provenance=provenance,
            weights_sha256=digest,
            diagnostics=(
                AnalysisWarning(code="fit_unavailable", severity="error", message=str(exc)),
            ),
        )
    warnings = tuple(
        AnalysisWarning(
            code=reason,
            severity="warning",
            message=f"Refit with {recovery.used} after {reason.replace('_', ' ')}.",
        )
        for reason in recovery.fallback_reasons
    )
    warnings += recovery.radii.diagnostics if recovery.fit is None else recovery.fit.diagnostics
    status = "partial" if warnings else "success"
    if not recovery.fit or not recovery.fit.estimates:
        status = "not_applicable"
    return RadiusFitResult(
        status=status,
        provenance=provenance,
        weights_sha256=digest,
        recovery=recovery,
        diagnostics=warnings,
    )


class CalibrationRequest(CalibrationSpec, ToolRequest):
    """Measured current (charging positive), terminal voltage and rest anchor for two full discharges."""


def calibration_example() -> CalibrationRequest:
    """Synthetic 5 Ah, 40 mΩ fixture for testing the fitting interface."""

    def discharge(load_a: float) -> Discharge:
        duration = int(18000 / load_a)
        times = tuple(range(0, duration + 1, 60))
        return Discharge(
            time_s=times,
            current_a=(-load_a,) * len(times),
            voltage_v=tuple(
                round(2.54 + 1.64 * (1 - t / duration) ** 0.5 - 0.04 * load_a, 6) for t in times
            ),
            temperature_c=25,
            rested_voltage_v=4.18,
            rest_s=7200,
        )

    slow, fast = discharge(0.5), discharge(2.5)
    return CalibrationRequest(
        cell_id="synthetic-5ah",
        source_sha256=canonical_config_sha256(
            {"slow": slow.model_dump(mode="json"), "fast": fast.model_dump(mode="json")}
        ),
        slow=slow,
        fast=fast,
    )


class CalibrationResult(AnalysisToolResult):
    curve: CellCurve | None = None


def calibrate_cell(
    request: CalibrationRequest, *, code_revision: str = "0.1.0"
) -> CalibrationResult:
    """Return a portable numeric calibration. Caller-supplied data stays local."""
    provenance = model_provenance(request, "calibrate_cell", code_revision)
    try:
        curve = calibrate(request)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return CalibrationResult(
            status="not_applicable",
            provenance=provenance,
            diagnostics=(
                AnalysisWarning(code="calibration_failed", severity="error", message=str(exc)),
            ),
        )
    return CalibrationResult(status="success", curve=curve, provenance=provenance)
