"""Machine-readable discovery metadata for registered tools."""

from typing import Literal

from pydantic import Field

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.diagnostics import AnalysisWarning

Modality = Literal["cycling", "impedance", "microscopy", "mechanical", "simulation"]


class ScientificRequirement(DomainModel):
    """A stable check ID linked to a deterministic check in the handler or kernel."""

    check_id: NonBlankText
    description: NonBlankText
    severity: Literal["required", "recommended"]


class RequirementOutcome(DomainModel):
    """What one requirement check found for a particular request and dataset."""

    check_id: NonBlankText
    status: Literal["passed", "failed", "unknown"]
    diagnostics: tuple[AnalysisWarning, ...] = ()


class ToolCapability(DomainModel):
    """What a tool accepts, what it checks, and what it produces."""

    name: NonBlankText
    version: NonBlankText
    description: NonBlankText
    accepted_modalities: tuple[Modality, ...] = Field(min_length=1)
    required_columns: tuple[NonBlankText, ...] = ()
    scientific_requirements: tuple[ScientificRequirement, ...] = ()
    produces: tuple[NonBlankText, ...] = ()


DCR_CAPABILITY = ToolCapability(
    name="analyze_dcr",
    version="1.0.0",
    description=(
        "Estimate DC resistance at configured times after onset for every constant-current "
        "pulse in the selected cycling datasets, and summarize by cell, design, batch, or cycle."
    ),
    accepted_modalities=("cycling",),
    required_columns=("test_time_second", "voltage_volt", "current_ampere"),
    scientific_requirements=(
        ScientificRequirement(
            check_id="charging_positive_current",
            description="Stored current is charging-positive (cycling.v1).",
            severity="required",
        ),
        ScientificRequirement(
            check_id="rest_before_pulse",
            description="Each pulse is preceded by rest covering baseline_window_s.",
            severity="required",
        ),
        ScientificRequirement(
            check_id="pulse_covers_measurement_time",
            description="The pulse lasts at least as long as each requested measurement time.",
            severity="required",
        ),
        ScientificRequirement(
            check_id="sampling_within_gap_limit",
            description="Samples around each measurement time are within the interpolation gap.",
            severity="required",
        ),
        ScientificRequirement(
            check_id="design_active_area",
            description="Area-specific resistance needs the positive electrode active area.",
            severity="recommended",
        ),
    ),
    produces=("DCRResult", "dcr_attempts.v1"),
)
