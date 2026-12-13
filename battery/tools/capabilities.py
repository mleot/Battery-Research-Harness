"""Machine-readable tool capability and scientific applicability declarations."""

from typing import Literal

from pydantic import Field

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.dataset import DatasetModality
from battery.domain.diagnostics import AnalysisWarning

RequirementSeverity = Literal["required", "recommended"]
RequirementStatus = Literal["passed", "failed", "unknown"]


class ScientificRequirement(DomainModel):
    """Declarative scientific applicability requirement checked before or during execution."""

    check_id: NonBlankText
    description: NonBlankText
    severity: RequirementSeverity


class RequirementOutcome(DomainModel):
    """Deterministic result of evaluating one scientific requirement."""

    check_id: NonBlankText
    status: RequirementStatus
    diagnostics: tuple[AnalysisWarning, ...] = ()


class ToolCapability(DomainModel):
    """Discovery metadata for a registered scientific analysis tool."""

    name: NonBlankText
    version: NonBlankText
    description: NonBlankText
    accepted_modalities: tuple[DatasetModality, ...] = Field(min_length=1)
    required_columns: tuple[NonBlankText, ...] = ()
    scientific_requirements: tuple[ScientificRequirement, ...] = ()
    produces: tuple[NonBlankText, ...] = ()


DCR_TOOL_CAPABILITY = ToolCapability(
    name="analyze_dcr",
    version="1.0",
    description=(
        "Estimate DC internal resistance (ohm) from current pulses across selected cycling "
        "datasets. Call list_datasets first to discover dataset_ids, cell_ids, design_ids, "
        "test_run_ids, modalities, and protocol_family values, then pass them under selection."
    ),
    accepted_modalities=("cycling",),
    required_columns=("test_time_second", "voltage_volt", "current_ampere"),
    scientific_requirements=(
        ScientificRequirement(
            check_id="cycling_modality",
            description="Selected datasets must have cycling modality and canonical charging-positive current.",
            severity="required",
        ),
        ScientificRequirement(
            check_id="baseline_coverage",
            description="Each pulse requires full pre-pulse baseline_window_s coverage without excessive gaps.",
            severity="required",
        ),
        ScientificRequirement(
            check_id="pulse_duration_and_sampling",
            description="Pulse duration must cover requested measurement times within the interpolation gap limit.",
            severity="required",
        ),
    ),
    produces=("dcr_summary", "dcr_measurements_parquet"),
)

LIST_DATASETS_CAPABILITY = ToolCapability(
    name="list_datasets",
    version="1.0",
    description=(
        "List cataloged datasets and their metadata (dataset_id, modality, origin, cell_id, "
        "design_id, batch_id, protocol_family, test_run_id) without opening Parquet files. "
        "Call this first to discover valid IDs before invoking an analysis tool."
    ),
    accepted_modalities=("cycling", "impedance", "microscopy", "mechanical", "simulation"),
    produces=("dataset_catalog",),
)
