"""Structured diagnostics shared across scientific methods, tools, and workflows."""

from typing import Literal

from battery.domain.base import DomainModel, NonBlankText

DiagnosticSeverity = Literal["info", "warning", "error"]


class AnalysisWarning(DomainModel):
    """Machine-readable diagnostic emitted by a scientific method or workflow."""

    code: NonBlankText
    severity: DiagnosticSeverity
    message: NonBlankText
    affected_ids: tuple[NonBlankText, ...] = ()
