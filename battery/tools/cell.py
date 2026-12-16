"""Typed prediction SDK shared with the HTTP and MCP adapters."""

from pydantic import Field

from battery.domain.diagnostics import AnalysisWarning
from battery.ml.adaptive import (
    ENVELOPE,
    Calibration,
    Engine,
    Envelope,
    Learned,
    Prediction,
    PredictionSpec,
    predict,
)
from battery.tools.ensemble import load_ensemble
from battery.tools.model_provenance import model_provenance
from battery.tools.schemas import AnalysisToolResult, ToolRequest, ToolResult


class PredictionRequest(PredictionSpec, ToolRequest):
    """One Chen2020 current profile. Use describe_predictor for the learned envelope."""


EXAMPLE = PredictionRequest(
    mode="corrected", initial_soc=0.4, current_a=(0.0,) + (-1.0,) * 60 + (0.0,) * 20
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
    calibration: dict[Learned, Calibration] = Field(default_factory=dict)
    weights_sha256: str | None = None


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
        ("coupled", "SPMe with a neural reaction distribution inside the electrolyte equation"),
    ):
        try:
            manifest, _ = load_ensemble(mode)
        except (OSError, ValueError, KeyError):
            continue
        digest = manifest.weights_sha256
        modes[mode] = description
        calibration[mode] = manifest.calibration[mode]
    return ModelCard(
        modes=modes,
        calibration=calibration,
        weights_sha256=digest,
        envelope=ENVELOPE,
        limitations="Synthetic Chen2020 research only. Disagreement and error indicators apply to candidate voltage only. They cannot guarantee accuracy or detect all unseen profiles.",
        example=EXAMPLE if "corrected" in modes else EXAMPLE.model_copy(update={"mode": "spme"}),
    )


def predict_cell(request: PredictionRequest, *, code_revision: str = "0.1.0") -> PredictionResult:
    """Execute a guarded trajectory with provenance and explicit fallback diagnostics."""
    provenance = model_provenance(request, "predict_cell", code_revision)
    members = ()
    calibration = None
    digest = None
    if request.mode in ("corrected", "coupled") and not request.outside():
        try:
            manifest, members = load_ensemble(request.mode)
            calibration = manifest.calibration[request.mode]
            digest = manifest.weights_sha256
        except (OSError, ValueError, KeyError):
            # The scientific selector handles unavailable weights like any other rejection.
            members = ()
    try:
        prediction = predict(request, members, calibration)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return PredictionResult(
            status="not_applicable",
            provenance=provenance,
            weights_sha256=digest,
            diagnostics=(
                AnalysisWarning(code="physics_failed", severity="error", message=str(exc)),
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
    return PredictionResult(
        status="partial" if diagnostics else "success",
        prediction=prediction,
        weights_sha256=digest,
        diagnostics=diagnostics,
        provenance=provenance,
    )
