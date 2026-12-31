"""Offline anode particle SDK and numeric ensemble loading."""

from hashlib import sha256
from importlib.resources import files
from io import BytesIO

import numpy as np

from battery.domain.diagnostics import AnalysisWarning
from battery.ml.particle_prediction import ParticlePrediction, ParticleSpec, predict
from battery.simulation.solver import SimulationError
from battery.tools.citations import attributed
from battery.tools.model_provenance import model_provenance
from battery.tools.schemas import AnalysisToolResult, ToolRequest

DIGEST = "43be065a09d7ecbef06a9bc02562e7dac55dcd48ee63254c66e387365244688c"
CONTROL_DIGEST = "3325d20f61fbd2cbeabd578a10683da8eaa4f769c4893208beee0412bc8d7af2"


class ParticleRequest(ParticleSpec, ToolRequest):
    """Fixed Chen2020 negative particle at 50% SOC. Uses the entire current recipe."""


class ParticleResult(AnalysisToolResult):
    prediction: ParticlePrediction | None = None
    weights_sha256: str | None = None
    data_weight: float | None = None
    temporal_std: int | None = None


EXAMPLE = ParticleRequest(
    mode="hybrid",
    temporal_std=10,
    time_s=(0, 1, 150, 299, 300, 450, 600),
    current_a=(0, -0.5, -0.5, -0.5, 0, 0, 0),
)


def _load(request: ParticleRequest) -> tuple[dict[str, np.ndarray], float, float, str, int]:
    std = request.temporal_std or (100 if request.length_scale == 0.1 else 10)
    control = request.length_scale == 0.1 and std == 10
    expected = CONTROL_DIGEST if control else DIGEST
    raw = (
        files("battery.tools")
        .joinpath("particle-control.npz" if control else "particle.npz")
        .read_bytes()
    )
    if sha256(raw).hexdigest() != expected:
        raise ValueError("unexpected particle coefficients")
    prefix = f"{int(request.length_scale == 0.1)}.{request.mode}."
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        model = {k.removeprefix(prefix): archive[k] for k in archive if k.startswith(prefix)}
        return model, float(archive["initial"]), float(model.pop("weight")), expected, std


def predict_particle(request: ParticleRequest, *, code_revision: str = "0.1.0") -> ParticleResult:
    """Evaluate a guarded operator or directly solve the Chen2020 SPM."""
    model = initial = weight = digest = std = None
    if request.mode != "spm":
        try:
            model, initial, weight, digest, std = _load(request)
        except (OSError, ValueError, KeyError):
            # Missing or modified installed weights trigger the same whole-profile fallback.
            model = None
    provenance = model_provenance(request, "predict_particle", code_revision)
    try:
        result = predict(request, model, initial)
    except SimulationError as exc:
        return ParticleResult(
            status="not_applicable",
            provenance=provenance,
            diagnostics=(
                AnalysisWarning(code="spm_unavailable", severity="error", message=str(exc)),
            ),
        )
    messages = {
        "weights_unavailable": "Installed coefficients could not be verified. Used the SPM.",
        "ensemble_spread": "Surface predictions disagreed beyond the requested limit. Used the SPM.",
        "inventory_error": "Mean concentration departed from the integrated current. Used the SPM.",
    }
    return ParticleResult(
        status="partial" if result.fallback_reasons else "success",
        provenance=attributed(provenance, "chen2020" if result.used == "spm" else "particle"),
        prediction=result,
        weights_sha256=digest,
        temporal_std=std,
        data_weight=weight,
        diagnostics=tuple(
            AnalysisWarning(code=reason, severity="warning", message=messages[reason])
            for reason in result.fallback_reasons
        ),
    )
