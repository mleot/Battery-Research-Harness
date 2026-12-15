"""Optional modeling tools. Load only when explicitly enabled by the host."""

import platform
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Self
from uuid import uuid4

import numpy as np
import polars as pl
from pydantic import Field, model_validator

from battery.data.repository import ArtifactStore, BatteryRepository
from battery.domain.dataset import DatasetKey, DatasetRef
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.parameter import ScalarParameter
from battery.domain.provenance import (
    AnalysisProvenance,
    canonical_config_sha256,
    serialize_resolved_config,
)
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


def _provenance(
    request: ToolRequest, name: str, revision: str, datasets: tuple[DatasetRef, ...] = ()
) -> AnalysisProvenance:
    config, digest = serialize_resolved_config(request)
    env = {p: version(p) for p in ("numpy", "scipy", "pybamm", "pybammsolvers", "casadi", "polars")}
    env["python"] = platform.python_version()
    return AnalysisProvenance(
        analysis_id=uuid4().hex,
        tool_name=name,
        tool_version="1.0",
        method_name=name,
        method_version="1.0",
        code_revision=revision,
        input_datasets=datasets,
        resolved_config=config,
        resolved_config_sha256=digest,
        environment_sha256=canonical_config_sha256(env),
        executed_at=datetime.now(UTC),
    )


def _failure(exc: Exception) -> tuple[AnalysisWarning, ...]:
    return (AnalysisWarning(code="model_unavailable", severity="error", message=str(exc)),)


def simulate_cell(
    request: SimulationRequest, *, store: ArtifactStore | None, code_revision: str
) -> SimulationResult:
    provenance = _provenance(request, "simulate_cell", code_revision)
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
        provenance=provenance,
    )


def fit_cell(request: FitRequest, *, code_revision: str) -> FitResult:
    provenance = _provenance(request, "fit_cell", code_revision)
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
        provenance=provenance,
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
        provenance=_provenance(request, "analyze_impedance", code_revision, datasets),
    )


def register_modeling(
    registry: ToolRegistry,
    *,
    repo: BatteryRepository,
    store: ArtifactStore | None,
    code_revision: str,
) -> None:
    for name, description, request, result, handler in (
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
