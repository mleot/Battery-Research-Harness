"""Optional modeling tools. Load only when explicitly enabled by the host."""

from typing import Self

import numpy as np
import polars as pl
from pydantic import Field, model_validator

from battery.data.repository import ArtifactStore, BatteryRepository
from battery.domain.dataset import DatasetKey
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.parameter import ScalarParameter
from battery.science.impedance import CircuitFit, ImpedanceFitSpec, fit_impedance
from battery.simulation.inference import ParameterFitResult, ParameterFitSpec, fit_parameters
from battery.simulation.models import (
    ModelInspection,
    ModelSpec,
    SimulationSpec,
    inspect_pybamm_model,
)
from battery.simulation.parameters import Coordinate
from battery.simulation.sensitivities import SensitivityResult, SensitivitySpec, screen
from battery.simulation.solver import SimulationError, Simulator
from battery.tools.capabilities import ToolCapability
from battery.tools.citations import attributed
from battery.tools.model_provenance import model_provenance
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.schemas import AnalysisToolResult, ToolRequest, ToolResult


class InspectRequest(ToolRequest):
    model: ModelSpec = Field(
        default=ModelSpec(), description="Pinned lithium-ion model and options."
    )


class InspectResult(ToolResult):
    inspection: ModelInspection


class SimulationRequest(ToolRequest):
    simulation: SimulationSpec = Field(
        description="Explicit linearly interpolated charging-positive current recipe and solver settings."
    )
    coordinates: tuple[Coordinate, ...] = Field(
        default=(), description="Ordered log coordinates for optional voltage derivatives."
    )
    sensitivity: SensitivitySpec = Field(
        default=SensitivitySpec(), description="Independent voltage noise and resolution limits."
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.simulation.experiment.time_s) > 512 or self.simulation.requested_fields != (
            "Voltage [V]",
        ):
            raise ValueError("interactive tools support voltage and up to 512 time samples")
        if len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError("coordinates must be distinct")
        return self


class SimulationResult(AnalysisToolResult):
    voltage_v: tuple[float, ...] = ()
    reference: tuple[ScalarParameter, ...] = ()
    sensitivity: SensitivityResult | None = None


class FitRequest(ToolRequest):
    simulation: SimulationSpec = Field(description="The observation grid and model to fit.")
    coordinates: tuple[Coordinate, ...] = Field(
        min_length=1, description="Log coordinates in optimizer order."
    )
    observations_v: tuple[float, ...] = Field(description="Terminal voltages in recipe time order.")
    fit: ParameterFitSpec = Field(description="Search bounds, starts and noise settings.")

    @model_validator(mode="after")
    def _check(self) -> Self:
        SimulationRequest(simulation=self.simulation, coordinates=self.coordinates)
        if len(self.observations_v) != len(self.simulation.experiment.time_s) or len(
            self.coordinates
        ) != len(self.fit.starts[0]):
            raise ValueError("observations and starts must match protocol and coordinates")
        if len(self.fit.starts) * self.fit.max_evaluations > 128:
            raise ValueError("interactive fit budget exceeded")
        return self


class FitResult(AnalysisToolResult):
    fit: ParameterFitResult | None = None


class ImpedanceRequest(ToolRequest):
    dataset: DatasetKey = Field(description="Exact catalog revision of a signed complex spectrum.")
    method: ImpedanceFitSpec = ImpedanceFitSpec()


class ImpedanceResult(AnalysisToolResult):
    fit: CircuitFit | None = None


def _failure(exc: Exception) -> tuple[AnalysisWarning, ...]:
    return (AnalysisWarning(code="model_unavailable", severity="error", message=str(exc)),)


def simulate_cell(
    request: SimulationRequest, *, store: ArtifactStore | None, code_revision: str
) -> SimulationResult:
    provenance = model_provenance(request, "simulate_cell", code_revision)
    try:
        sim = Simulator(request.simulation, request.coordinates)
        trajectory = sim.solve(
            np.zeros(len(request.coordinates)), derivatives=bool(request.coordinates)
        )
    except SimulationError as exc:
        return SimulationResult(
            status="not_applicable", diagnostics=_failure(exc), provenance=provenance
        )
    diagnostics = ()
    sensitivity = None
    table = {
        "time_s": trajectory.time_s,
        "current_a": request.simulation.experiment.current_a,
        "voltage_v": trajectory.voltage_v,
    }
    if trajectory.jacobian_v is not None:
        sensitivity = screen(trajectory.jacobian_v, request.sensitivity)
        diagnostics = sensitivity.diagnostics
        table.update(
            {
                f"dV_dlog_{k}_v": col
                for k, col in zip(request.coordinates, trajectory.jacobian_v.T, strict=True)
            }
        )
    artifacts = ()
    if store is not None:
        artifacts = (
            store.write_bytes(
                artifact_id=provenance.analysis_id,
                media_type="text/csv",
                data=pl.DataFrame(table).write_csv().encode(),
                schema_version="simulation.v1",
            ),
        )
    return SimulationResult(
        status="partial" if diagnostics else "success",
        diagnostics=diagnostics,
        voltage_v=trajectory.voltage_v,
        reference=sim.reference,
        sensitivity=sensitivity,
        artifacts=artifacts,
        provenance=attributed(provenance, "chen2020"),
    )


def fit_cell(request: FitRequest, *, code_revision: str) -> FitResult:
    provenance = model_provenance(request, "fit_cell", code_revision)
    try:
        sim = Simulator(request.simulation, request.coordinates)
        fit = fit_parameters(
            sim.response, np.asarray(request.observations_v), sim.reference, request.fit
        )
    except ValueError as exc:
        return FitResult(status="not_applicable", diagnostics=_failure(exc), provenance=provenance)
    status = "partial" if fit.diagnostics else "success"
    return FitResult(
        status=status if fit.estimates else "not_applicable",
        fit=fit,
        diagnostics=fit.diagnostics,
        provenance=attributed(provenance, "chen2020") if fit.estimates else provenance,
    )


def analyze_impedance(
    request: ImpedanceRequest, *, repo: BatteryRepository, code_revision: str
) -> ImpedanceResult:
    datasets = ()
    try:
        dataset = repo.get_dataset(request.dataset.dataset_id, request.dataset.revision)
        datasets = (dataset,)
        if dataset.modality != "impedance":
            raise ValueError("expected impedance data")
        repo.verify_dataset(dataset)
        data = repo.scan(dataset).collect()
        result = fit_impedance(
            data["frequency_hertz"].to_numpy(),
            data["real_impedance_ohm"].to_numpy(),
            data["imaginary_impedance_ohm"].to_numpy(),
            request.method,
        )
        fit, diagnostics = result.fit, result.diagnostics
    except (ValueError, KeyError, OSError, pl.exceptions.PolarsError) as exc:
        fit = None
        diagnostics = (
            AnalysisWarning(code="spectrum_unavailable", severity="error", message=str(exc)),
        )
    return ImpedanceResult(
        status="success" if fit else "not_applicable",
        fit=fit,
        diagnostics=diagnostics,
        provenance=model_provenance(request, "analyze_impedance", code_revision, datasets),
    )


def register_modeling(
    registry: ToolRegistry,
    *,
    repo: BatteryRepository,
    store: ArtifactStore | None,
    code_revision: str,
) -> None:
    from battery.tools.cell import (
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
        describe_predictor,
        fit_particle_radii,
        predict_cell,
        replay_cell,
    )
    from battery.tools.measured import MeasuredRequest, MeasuredResult, predict_measured
    from battery.tools.particle import ParticleRequest, ParticleResult, predict_particle
    from battery.tools.transport_confidence import (
        ConfidenceRequest,
        ConfidenceResult,
        predict_confident,
    )
    from battery.tools.transport_stream import StreamRequest, StreamResult, advance_cell

    for name, description, request, result, handler in (
        (
            "predict_confident",
            "Predict a nominal Chen2020 profile with validation-selected electrolyte transport and a synthetic voltage error guard. Rejected drives restart in physics. See describe_predictor.confidence_example.",
            ConfidenceRequest,
            ConfidenceResult,
            lambda r: predict_confident(r, code_revision=code_revision),
        ),
        (
            "predict_measured",
            "Predict LG M50 voltage only. Defaults to nominal SPMe. Choose dynamic for the guarded cell 02 correction at a rested −0.5 or −2.5 A discharge start. See describe_predictor.measured_example.",
            MeasuredRequest,
            MeasuredResult,
            lambda r: predict_measured(r, code_revision=code_revision),
        ),
        (
            "advance_cell",
            "Advance an uncalibrated research SPMe trajectory by up to 600 s on a 5 s grid. Supply checkpoint as previous and repeat the last current and time to resume. Charging positive.",
            StreamRequest,
            StreamResult,
            lambda r: advance_cell(r, code_revision=code_revision),
        ),
        (
            "predict_particle",
            "Predict offline Chen2020 anode concentration at 50% SOC from a 600 s recipe. Choose spm, physics, data or hybrid. Learned modes can fall back to PyBaMM.",
            ParticleRequest,
            ParticleResult,
            lambda r: predict_particle(r, code_revision=code_revision),
        ),
        (
            "describe_predictor",
            "Get available cell models, the calibrated voltage limits and an example recipe.",
            ToolRequest,
            ModelCard,
            lambda r: describe_predictor(),
        ),
        (
            "predict_cell",
            "Predict a charging-positive trajectory. Learned modes fall back to SPMe or DFN when uncertain. See describe_predictor.",
            PredictionRequest,
            PredictionResult,
            lambda r: predict_cell(r, code_revision=code_revision),
        ),
        (
            "calibrate_cell",
            "Fit a Chen2020 SPMe calibration from two full LG M50 discharges near −0.5 and −2.5 A (negative discharge, seconds, volts, gaps ≤60 s). Try python -m battery.tools.predict --calibration-example. Check status and diagnostics before using curve in predict_cell or replay_cell.",
            CalibrationRequest,
            CalibrationResult,
            lambda r: calibrate_cell(r, code_revision=code_revision),
        ),
        (
            "replay_cell",
            "Compare a predicted trajectory with timed voltage samples and report signed bias, RMSE and maximum error in mV.",
            ReplayRequest,
            ReplayResult,
            lambda r: replay_cell(r, code_revision=code_revision),
        ),
        (
            "fit_particle_radii",
            "Screen identifiability and fit two radii with fixed diffusivities. Use spme, dfn, coupled or solid.",
            RadiusRequest,
            RadiusFitResult,
            lambda r: fit_particle_radii(r, code_revision=code_revision),
        ),
        (
            "inspect_pybamm_model",
            "Inspect symbolic PyBaMM parameters, fields and Chen2020 compatibility.",
            InspectRequest,
            InspectResult,
            lambda r: InspectResult(inspection=inspect_pybamm_model(r.model)),
        ),
        (
            "simulate_cell",
            "Simulate a charging-positive recipe and optionally screen voltage sensitivities.",
            SimulationRequest,
            SimulationResult,
            lambda r: simulate_cell(r, store=store, code_revision=code_revision),
        ),
        (
            "fit_cell",
            "Fit particle properties to explicit voltage samples using bounded log ratios.",
            FitRequest,
            FitResult,
            lambda r: fit_cell(r, code_revision=code_revision),
        ),
        (
            "analyze_impedance",
            "Fit a single RC arc to a verified signed impedance spectrum.",
            ImpedanceRequest,
            ImpedanceResult,
            lambda r: analyze_impedance(r, repo=repo, code_revision=code_revision),
        ),
    ):
        capability = ToolCapability(
            name=name,
            version="1.0",
            description=description,
            accepted_modalities=("impedance",) if name == "analyze_impedance" else ("simulation",),
            produces=(result.__name__,),
        )
        registry.register(RegisteredTool(capability, request, result, handler))
