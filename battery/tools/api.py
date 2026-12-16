"""Local optional HTTP adapter. Start with uvicorn battery.tools.api:app."""

from typing import Annotated

from fastapi import Body, FastAPI

from battery.tools.cell import (
    EXAMPLE,
    ModelCard,
    PredictionRequest,
    PredictionResult,
    describe_predictor,
    predict_cell,
)

app = FastAPI(
    title="Battery Research • Cell prediction",
    version="1.0",
    description="Simulate one charging-positive Chen2020 profile. Start with the model card for a runnable example. A partial result contains a complete physics fallback. An inapplicable run has no prediction.",
)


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
