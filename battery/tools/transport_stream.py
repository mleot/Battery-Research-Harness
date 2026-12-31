"""Stateless research endpoint for resumable, charging-positive SPMe current packets."""

from battery.domain.diagnostics import AnalysisWarning
from battery.ml.adaptive import Transport
from battery.ml.transport_stream import StreamTrace, TransportState, Window, advance, summarize
from battery.simulation.transport_parameters import TransportParameters
from battery.tools.citations import attributed
from battery.tools.ensemble import load_transport
from battery.tools.model_provenance import model_provenance
from battery.tools.schemas import AnalysisToolResult, ToolRequest


class StreamRequest(Window, ToolRequest):
    """Absolute time in seconds, repeating the last time and current on resume."""

    mode: Transport = "spme_hybrid"
    include_electrolyte: bool = False


EXAMPLE = StreamRequest(
    parameters=TransportParameters(initial_soc=0.55), time_s=(0, 5, 120), current_a=(0, -1, -1)
)


class StreamResult(AnalysisToolResult):
    trace: StreamTrace | None = None
    checkpoint: TransportState | None = None
    weights_sha256: str | None = None


def advance_cell(request: StreamRequest, *, code_revision: str = "0.1.0") -> StreamResult:
    """Emit only new samples. No server state and no cold-start substitution on failure."""
    provenance = model_provenance(request, "advance_cell", code_revision)
    try:
        members, _, digest = load_transport(request.mode)
    except (KeyError, OSError, ValueError):
        warning = AnalysisWarning(
            code="ensemble_unavailable",
            severity="error",
            message="Cannot verify the requested SPMe ensemble.",
        )
    else:
        try:
            segment = advance(request, members)
        except (ValueError, RuntimeError, FloatingPointError):
            warning = AnalysisWarning(
                code="incompatible_or_invalid_state",
                severity="error",
                message="Check the ensemble, cell limits and checkpoint. No samples were committed.",
            )
        else:
            return StreamResult(
                status="partial",
                provenance=attributed(provenance, "chen2020"),
                trace=summarize(segment, request.include_electrolyte),
                checkpoint=segment.state,
                weights_sha256=digest,
                diagnostics=(
                    AnalysisWarning(
                        code="uncalibrated_stream",
                        severity="warning",
                        message="Research only. Ensemble spread is uncalibrated. Replay the full drive in physics for validation.",
                    ),
                ),
            )
    return StreamResult(status="not_applicable", provenance=provenance, diagnostics=(warning,))
