"""Serve the frozen LG M50 residual only on supported rested discharge starts."""

from hashlib import sha256
from importlib.resources import files
from typing import Literal, Self

from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.protocol import ProtocolProgram
from battery.domain.provenance import ArtifactRef, SHA256Hex
from battery.ml.adaptive import PredictionSpec, predict
from battery.ml.measured_dynamics import Drive, DynamicsCurve
from battery.ml.measured_dynamics import predict as predict_dynamics
from battery.simulation.calibration import FULL
from battery.tools.citations import attributed
from battery.tools.model_provenance import model_provenance
from battery.tools.schemas import AnalysisToolResult, ToolRequest

ASSET = "lg-m50-dynamics.json"
CURVE_SHA256 = "c8f0204473dc2e1f7624e2d6e59005ccdc00d8fec2ff954dd5f7f712c67dfa28"
Mode = Literal["spme", "dynamic"]


class MeasuredRequest(ToolRequest):
    """Charging-positive linear current knots. No observed voltages or user coefficients."""

    family: Literal["LG_M50"] = Field(description="Confirm the cell family explicitly.")
    mode: Mode = Field(
        default="spme", description="Choose dynamic to apply the frozen cell 02 residual."
    )
    time_s: tuple[float, ...] = Field(
        min_length=2,
        max_length=512,
        description="Seconds from first loaded sample, up to 1200 s. Correction needs at least 60 s and gaps ≤60 s.",
    )
    current_a: tuple[float, ...] = Field(
        min_length=2,
        max_length=512,
        description="Charging positive, up to ±3 A. Correction requires nearly constant −0.5 or −2.5 A.",
    )
    initial_soc: float = Field(gt=0, lt=1, description="Fraction. Correction requires 0.999999.")
    temperature_c: float = Field(
        ge=20, le=30, description="Temperature in °C. Correction requires 25–29 °C."
    )
    preceding_rest_s: float | None = Field(
        default=None,
        ge=0,
        description="Rest before discharge in seconds. Correction requires at least 3600 s.",
    )

    def drive(self) -> Drive:
        return Drive(
            family=self.family,
            initial_soc=self.initial_soc,
            temperature_c=self.temperature_c,
            preceding_rest_s=self.preceding_rest_s,
            program=ProtocolProgram(
                protocol_id="lg-m50-start",
                revision=1,
                time_s=self.time_s,
                current_a=self.current_a,
            ),
        )

    @model_validator(mode="after")
    def _supported(self) -> Self:
        self.drive()
        return self


EXAMPLE = MeasuredRequest(
    family="LG_M50",
    mode="dynamic",
    initial_soc=FULL,
    temperature_c=26.7,
    preceding_rest_s=7200,
    time_s=(0, 30, 60, 90, 120),
    current_a=(-0.5,) * 5,
)


class FrozenDynamics(DomainModel):
    doi: Literal["10.5281/zenodo.4032561"]
    method_sha256: SHA256Hex
    curve: DynamicsCurve


class MeasuredPrediction(DomainModel):
    requested: Mode
    used: Mode
    time_s: tuple[float, ...]
    voltage_v: tuple[float, ...]
    spme_v: tuple[float, ...] = Field(
        description="Nominal SPMe voltage for the same complete drive."
    )
    fallback_reasons: tuple[str, ...] = ()


class MeasuredResult(AnalysisToolResult):
    prediction: MeasuredPrediction | None = None
    curve_sha256: SHA256Hex | None = None
    training: FrozenDynamics | None = None
    scope: str = (
        "Research prediction for LG M50 discharge starts only. The fitted residual changes "
        "terminal voltage only. Tested on cells 03 and 04 from the same campaign."
    )


def load_curve() -> FrozenDynamics:
    payload = files("battery.tools").joinpath(ASSET).read_bytes()
    if sha256(payload).hexdigest() != CURVE_SHA256:
        raise ValueError("unexpected measured dynamics asset")
    return FrozenDynamics.model_validate_json(payload)


def predict_measured(request: MeasuredRequest, *, code_revision: str = "0.1.0") -> MeasuredResult:
    """Choose one voltage trace for the entire request. No extrapolation switch is exposed."""
    drive = request.drive()
    provenance = model_provenance(request, "predict_measured", code_revision)
    training = None
    reasons = ()
    if request.mode == "dynamic":
        reasons = tuple(f"outside_{axis}" for axis in drive.outside())
        if not reasons:
            try:
                training = load_curve()
            except (OSError, ValueError):
                reasons = ("curve_unavailable",)
    if training:
        artifact = ArtifactRef(
            artifact_id="lg-m50-dynamics",
            media_type="application/json",
            uri=f"package://battery.tools/{ASSET}",
            content_sha256=CURVE_SHA256,
            schema_version="1.0",
        )
        provenance = provenance.model_copy(update={"input_artifacts": (artifact,)})
    metadata = dict(
        provenance=provenance, training=training, curve_sha256=CURVE_SHA256 if training else None
    )
    try:
        if training:
            candidate = predict_dynamics(training.curve, drive)
            spme = candidate.spme_v
            if not all(2.5 <= v <= 4.2 for v in candidate.dynamic_v):
                reasons = ("corrected_voltage_cutoff",)
            voltage = spme if reasons else candidate.dynamic_v
        else:
            spec = PredictionSpec(
                mode="spme",
                time_s=request.time_s,
                current_a=request.current_a,
                initial_soc=request.initial_soc,
                temperature_c=request.temperature_c,
            )
            spme = voltage = predict(spec).voltage_v
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        return MeasuredResult(
            **metadata,
            status="not_applicable",
            diagnostics=(
                AnalysisWarning(code="physics_failed", severity="error", message=str(exc)),
            ),
        )
    metadata["provenance"] = attributed(
        provenance, "m50-calibration" if training and not reasons else "chen2020"
    )
    return MeasuredResult(
        **metadata,
        status="partial" if reasons else "success",
        prediction=MeasuredPrediction(
            requested=request.mode,
            used="spme" if reasons else request.mode,
            time_s=request.time_s,
            voltage_v=voltage,
            spme_v=spme,
            fallback_reasons=reasons,
        ),
        diagnostics=tuple(
            AnalysisWarning(
                code=reason,
                severity="warning",
                message=f"Used nominal SPMe on the whole LG profile due to {reason.replace('_', ' ')}.",
            )
            for reason in reasons
        ),
    )
