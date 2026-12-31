"""Local optional HTTP adapter. Start with uvicorn battery.tools.api:app."""

from typing import Annotated

from fastapi import Body, FastAPI, HTTPException
from pydantic import ValidationError

from battery.tools.cell import (
    EXAMPLE,
    TRANSPORT_EXAMPLE,
    CalibrationRequest,
    CalibrationResult,
    ModelCard,
    PredictionRequest,
    PredictionResult,
    RadiusFitResult,
    RadiusRequest,
    ReplayRequest,
    ReplayResult,
    calibrate_cell,
    calibrated_example,
    calibration_example,
    describe_predictor,
    fit_particle_radii,
    predict_cell,
    replay_cell,
    synthetic_examples,
)
from battery.tools.measured import EXAMPLE as MEASURED_EXAMPLE
from battery.tools.measured import MeasuredRequest, MeasuredResult, predict_measured
from battery.tools.particle import EXAMPLE as PARTICLE_EXAMPLE
from battery.tools.particle import ParticleRequest, ParticleResult, predict_particle
from battery.tools.research import ResearchResult, research
from battery.tools.transport_confidence import EXAMPLE as CONFIDENCE_EXAMPLE
from battery.tools.transport_confidence import (
    ConfidenceRequest,
    ConfidenceResult,
    predict_confident,
)
from battery.tools.transport_stream import EXAMPLE as STREAM_EXAMPLE
from battery.tools.transport_stream import StreamRequest, StreamResult, advance_cell

app = FastAPI(
    title="Battery Research • Cell prediction",
    version="1.0",
    description="Simulate one charging-positive Chen2020 profile. Start with the model card for a runnable example. Check partial results for fallback or accuracy warnings. An inapplicable run has no prediction.",
)


@app.post(
    "/v1/predictions/confident",
    tags=["Cell prediction"],
    summary="Apply the synthetic 600 s transport guard or fall back to physics",
)
def confident(
    request: Annotated[
        ConfidenceRequest,
        Body(
            openapi_examples={
                "balanced": {
                    "summary": "Reversing drive with a validation-selected ensemble",
                    "value": CONFIDENCE_EXAMPLE.model_dump(mode="json", exclude_unset=True),
                }
            }
        ),
    ],
) -> ConfidenceResult:
    return predict_confident(request)


@app.post(
    "/v1/predictions/measured",
    tags=["Cell prediction"],
    summary="Predict voltage at an LG M50 discharge start",
)
def measured(
    request: Annotated[
        MeasuredRequest,
        Body(
            openapi_examples={
                "dynamic": {
                    "summary": "Opt into the frozen cell 02 correction after two hours of rest",
                    "value": MEASURED_EXAMPLE.model_dump(mode="json", exclude_unset=True),
                }
            }
        ),
    ],
) -> MeasuredResult:
    return predict_measured(request)


@app.post(
    "/v1/streams",
    tags=["Cell prediction"],
    summary="Advance a research SPMe packet with an optional checkpoint",
)
def stream(
    request: Annotated[
        StreamRequest,
        Body(
            openapi_examples={
                "start": {
                    "summary": "Start a discharge",
                    "value": STREAM_EXAMPLE.model_dump(mode="json", exclude_unset=True),
                }
            }
        ),
    ],
) -> StreamResult:
    return advance_cell(request)


@app.post(
    "/v1/particles",
    tags=["Anode diffusion"],
    summary="Predict a 600 s SPM anode concentration profile",
)
def create_particle(
    request: Annotated[
        ParticleRequest,
        Body(
            openapi_examples={
                "pulse": {
                    "summary": "Guarded hybrid discharge and rest",
                    "value": PARTICLE_EXAMPLE.model_dump(mode="json", exclude_unset=True),
                }
            }
        ),
    ],
) -> ParticleResult:
    return predict_particle(request)


@app.get("/v1/predictor", tags=["Cell prediction"], summary="Explore models and calibration")
def predictor() -> ModelCard:
    return describe_predictor()


@app.post(
    "/v1/predictions",
    tags=["Cell prediction"],
    summary="Predict voltage and optional concentrations",
)
def create_prediction(
    request: Annotated[
        PredictionRequest,
        Body(
            openapi_examples={
                "calibrated": {
                    "summary": "LG M50 discharge with measured cell 02 calibration",
                    "value": calibrated_example().model_dump(mode="json", exclude_unset=True),
                },
                "spme_hybrid": {
                    "summary": "Nonlinear SPMe electrolyte and terminal voltage",
                    "value": TRANSPORT_EXAMPLE.model_dump(mode="json", exclude_unset=True),
                },
                "corrected": {
                    "summary": "Guarded voltage and field correction",
                    "value": EXAMPLE.model_dump(mode="json", exclude_unset=True),
                },
                "coupled": {
                    "summary": "Live neural electrolyte equation",
                    "value": {
                        **EXAMPLE.model_dump(mode="json", exclude_unset=True),
                        "mode": "coupled",
                    },
                },
                "solid": {
                    "summary": "Local particle diffusion and electrolyte coupling",
                    "value": {
                        **EXAMPLE.model_dump(mode="json", exclude_unset=True),
                        "mode": "solid",
                    },
                },
                "fallback": {
                    "summary": "Tight spread limit with DFN fallback",
                    "value": {
                        **EXAMPLE.model_dump(mode="json", exclude_unset=True),
                        "max_spread_mv": 0,
                        "fallback": "dfn",
                    },
                },
            }
        ),
    ],
) -> PredictionResult:
    return predict_cell(request)


@app.post(
    "/v1/replays",
    tags=["Cell prediction"],
    summary="Score predictions against timed voltage measurements",
)
def replay(
    request: Annotated[
        ReplayRequest,
        Body(
            openapi_examples={
                "synthetic": {
                    "summary": "Replay synthetic measurements at nominal radii",
                    "value": synthetic_examples()["replay_cell"],
                }
            }
        ),
    ],
) -> ReplayResult:
    return replay_cell(request)


@app.post(
    "/v1/fits/radii",
    tags=["Parameter recovery"],
    summary="Screen and fit negative and positive particle radii",
)
def fit_radii(
    request: Annotated[
        RadiusRequest,
        Body(
            openapi_examples={
                "synthetic": {
                    "summary": "Recover known synthetic radii",
                    "value": synthetic_examples()["fit_particle_radii"],
                }
            }
        ),
    ],
) -> RadiusFitResult:
    return fit_particle_radii(request)


@app.post(
    "/v1/calibrations", tags=["Cell calibration"], summary="Fit a measured LG M50 discharge curve"
)
def create_calibration(
    request: Annotated[
        CalibrationRequest,
        Body(
            openapi_examples={
                "synthetic": {
                    "summary": "Synthetic 5 Ah cell at −0.5 and −2.5 A",
                    "value": calibration_example().model_dump(mode="json", exclude_unset=True),
                }
            }
        ),
    ],
) -> CalibrationResult:
    """Supply two full discharges near −0.5 and −2.5 A, sampled at most 60 s apart.

    On success pass curve to cell_calibration.curve in a prediction or replay.
    For not_applicable inspect diagnostics. Invalid inputs return HTTP 422."""
    return calibrate_cell(request)


@app.get("/v1/research", tags=["Research"])
def lookup_research(id: str | None = None) -> ResearchResult:
    """List the catalog or return directly related methods and sources."""
    try:
        return research(id)
    except ValidationError as error:
        raise HTTPException(422, "Expected a nonblank research ID") from error
