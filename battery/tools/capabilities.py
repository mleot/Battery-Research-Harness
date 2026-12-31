"""Machine-readable tool capability and scientific applicability declarations."""

from typing import Literal, Self

from pydantic import model_validator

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
    accepted_modalities: tuple[DatasetModality, ...]  # Empty for metadata-only discovery.
    required_columns: tuple[NonBlankText, ...] = ()
    scientific_requirements: tuple[ScientificRequirement, ...] = ()
    produces: tuple[NonBlankText, ...] = ()

    @model_validator(mode="after")
    def check_modalities(self) -> Self:
        if not self.accepted_modalities and self.name != "research":
            raise ValueError("Scientific tools need at least one modality")
        return self


DCR_TOOL_CAPABILITY = ToolCapability(
    name="analyze_dcr",
    version="1.0",
    description="Estimate DC internal resistance from current pulses across selected cycling datasets.",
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

CYCLE_CAPACITY_CAPABILITY = ToolCapability(
    name="analyze_cycle_capacity",
    version="1.0",
    description="Analyze cycle capacity by aging cycle or observed discharge current.",
    accepted_modalities=("cycling",),
    required_columns=("test_time_second", "current_ampere"),
    produces=("cycle_capacity_records",),
)

LIST_DATASETS_CAPABILITY = ToolCapability(
    name="list_datasets",
    version="1.0",
    description="List cataloged datasets matching cell, design, protocol, or origin filters.",
    accepted_modalities=("cycling", "impedance", "microscopy", "mechanical", "simulation"),
    produces=("dataset_catalog",),
)


PREPARE_DATASET_CAPABILITY = ToolCapability(
    name="prepare_dataset",
    version="1.0",
    description="Verify and prepare an exact configured dataset revision for analysis.",
    accepted_modalities=("cycling", "impedance", "microscopy", "mechanical", "simulation"),
    produces=("dataset_reference",),
)
