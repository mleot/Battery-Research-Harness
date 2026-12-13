"""Tool handlers: resolve data at the boundary, call scientific kernels, and report results."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import median

import polars as pl

from battery.data.artifacts import ArtifactStore
from battery.data.repository import BatteryRepository
from battery.data.validation import validate_cycling_data
from battery.domain.cell import Cell
from battery.domain.dataset import DatasetRef
from battery.domain.diagnostics import AnalysisWarning, DiagnosticSeverity
from battery.domain.provenance import (
    AnalysisProvenance,
    ArtifactRef,
    ExecutionContext,
    serialize_resolved_config,
)
from battery.science.resistance import (
    DCRMeasurement,
    DCRProvenanceOutcome,
    attach_dcr_provenance,
    calculate_dcr,
)
from battery.science.segmentation import PulseWindow, detect_pulses, pulse_segments_for_window
from battery.tools.capabilities import DCR_CAPABILITY
from battery.tools.schemas import (
    DCRGroupKey,
    DCRGroupValue,
    DCRRequest,
    DCRResult,
    DCRStatus,
    DCRSummary,
)

_CYCLE_COLUMN = "cycle_count"
_TEMPERATURE_COLUMN = "ambient_temperature_celsius"
DCR_ATTEMPTS_SCHEMA = "dcr_attempts.v1"

GroupValue = str | int


@dataclass(frozen=True)
class _PulseOutcome:
    """One attempt with the catalog context needed for grouping and the detail table."""

    dataset: DatasetRef
    cell: Cell | None
    cycle_index: int | None
    group: tuple[GroupValue, ...]
    outcome: DCRProvenanceOutcome


def _warning(
    code: str, message: str, *affected_ids: str, severity: DiagnosticSeverity = "error"
) -> AnalysisWarning:
    return AnalysisWarning(
        code=code,
        severity=severity,
        message=message,
        affected_ids=affected_ids,
    )


def _select_datasets(
    request: DCRRequest, repo: BatteryRepository
) -> tuple[list[tuple[DatasetRef, Cell | None]], list[AnalysisWarning]]:
    """Apply catalog filters without reading measurements."""
    selection = request.selection
    candidates = repo.list_datasets(protocol_family=selection.protocol_family)
    selected: list[tuple[DatasetRef, Cell | None]] = []
    diagnostics: list[AnalysisWarning] = []
    for dataset in candidates:
        if selection.origin is not None and dataset.origin != selection.origin:
            continue
        if selection.test_run_ids is not None and dataset.test_run_id not in selection.test_run_ids:
            continue
        if selection.cell_ids is not None and dataset.cell_id not in selection.cell_ids:
            continue
        cell = repo.get_cell(dataset.cell_id) if dataset.cell_id is not None else None
        if selection.design_ids is not None and (
            cell is None or cell.design_id not in selection.design_ids
        ):
            continue
        if dataset.modality != "cycling":
            diagnostics.append(
                _warning(
                    "unsupported_modality",
                    f"DCR requires cycling data; {dataset.dataset_id} is {dataset.modality}.",
                    dataset.dataset_id,
                )
            )
            continue
        selected.append((dataset, cell))
    return selected, diagnostics


def _load_samples(dataset: DatasetRef, repo: BatteryRepository) -> pl.DataFrame | AnalysisWarning:
    """Read and validate a whole cycling dataset, or explain why it cannot be used."""
    try:
        samples = repo.scan(dataset).collect()
        validate_cycling_data(samples.lazy())
    except ValueError as error:
        return _warning(
            "invalid_cycling_data",
            f"{dataset.dataset_id} revision {dataset.revision} failed cycling.v1 checks: {error}",
            dataset.dataset_id,
        )
    except OSError as error:
        return _warning(
            "dataset_unreadable",
            f"{dataset.dataset_id} revision {dataset.revision} could not be read: {error}",
            dataset.dataset_id,
        )
    return samples


def _missing_channel(request: DCRRequest, samples: pl.DataFrame, cell: Cell | None) -> str | None:
    """Name the first requested filter or grouping that this dataset cannot evaluate."""
    catalog_keys = [key for key in request.group_by if key != "cycle"]
    if catalog_keys and cell is None:
        return f"grouping by {', '.join(catalog_keys)} requires cell metadata"
    has_cycles = (
        _CYCLE_COLUMN in samples.columns and samples.get_column(_CYCLE_COLUMN).null_count() == 0
    )
    if request.selection.cycle_range is not None and not has_cycles:
        return f"cycle_range requires a complete {_CYCLE_COLUMN!r} channel"
    if "cycle" in request.group_by and not has_cycles:
        return f"grouping by cycle requires a complete {_CYCLE_COLUMN!r} channel"
    if (
        request.selection.temperature_range_c is not None
        and _TEMPERATURE_COLUMN not in samples.columns
    ):
        return f"temperature_range_c requires the {_TEMPERATURE_COLUMN!r} channel"
    return None


def _group_value(key: DCRGroupKey, cell: Cell | None, cycle_index: int | None) -> GroupValue:
    """Return one group value; ``_missing_channel`` has already checked availability."""
    if key == "cycle":
        if cycle_index is None:
            raise ValueError("cycle grouping requires a cycle index")
        return cycle_index
    if cell is None:
        raise ValueError(f"{key} grouping requires cell metadata")
    return {"cell": cell.cell_id, "design": cell.design_id, "batch": cell.batch_id}[key]


def _pulse_temperature_c(samples: pl.DataFrame, window: PulseWindow) -> float | None:
    rows = samples.slice(
        window.pulse.start_row, window.pulse.stop_row_exclusive - window.pulse.start_row
    )
    temperatures = rows.get_column(_TEMPERATURE_COLUMN)
    if temperatures.null_count() or temperatures.is_nan().any():
        return None
    mean_c = temperatures.mean()
    return float(mean_c) if isinstance(mean_c, int | float) else None


def _analyze_dataset(
    request: DCRRequest,
    dataset: DatasetRef,
    cell: Cell | None,
    samples: pl.DataFrame,
    active_area_cm2: float | None,
) -> tuple[list[_PulseOutcome], list[AnalysisWarning]]:
    selection = request.selection
    diagnostics: list[AnalysisWarning] = []
    windows = detect_pulses(samples, spec=request.segmentation)
    if not windows:
        diagnostics.append(
            _warning(
                "no_pulses_detected",
                f"No constant-current pulses between {request.segmentation.minimum_duration_s} "
                f"and {request.segmentation.maximum_duration_s} s were found in "
                f"{dataset.dataset_id} revision {dataset.revision}.",
                dataset.dataset_id,
                severity="warning",
            )
        )
        return [], diagnostics

    has_cycles = (
        _CYCLE_COLUMN in samples.columns and samples.get_column(_CYCLE_COLUMN).null_count() == 0
    )
    outcomes: list[_PulseOutcome] = []
    for number, window in enumerate(windows, start=1):
        prefix = f"{dataset.dataset_id}@r{dataset.revision}:pulse-{number}"
        cycle_index = (
            int(samples.item(window.pulse.start_row, _CYCLE_COLUMN)) if has_cycles else None
        )
        if selection.cycle_range is not None and (
            cycle_index is None or not selection.cycle_range.contains(cycle_index)
        ):
            continue
        if selection.temperature_range_c is not None:
            temperature_c = _pulse_temperature_c(samples, window)
            if temperature_c is None:
                diagnostics.append(
                    _warning(
                        "temperature_unavailable",
                        "Pulse temperature is missing, so temperature_range_c cannot be applied.",
                        prefix,
                    )
                )
                continue
            if not selection.temperature_range_c.contains(temperature_c):
                continue

        group = tuple(_group_value(key, cell, cycle_index) for key in request.group_by)
        segments = pulse_segments_for_window(
            window, dataset=dataset, segment_id_prefix=prefix, cycle_index=cycle_index
        )
        pulse_rows = samples.slice(
            window.pulse.start_row, window.pulse.stop_row_exclusive - window.pulse.start_row
        )
        baseline_rows = (
            samples.slice(
                window.baseline.start_row,
                window.baseline.stop_row_exclusive - window.baseline.start_row,
            )
            if window.baseline is not None
            else None
        )
        attempts = calculate_dcr(
            pulse_rows,
            baseline_samples=baseline_rows,
            spec=request.method,
            active_area_cm2=active_area_cm2 if request.method.normalize_by_area else None,
        )
        outcomes.extend(
            _PulseOutcome(dataset, cell, cycle_index, group, outcome)
            for outcome in attach_dcr_provenance(attempts, segments=segments)
        )
    return outcomes, diagnostics


def _is_valid(outcome: DCRProvenanceOutcome) -> bool:
    return isinstance(outcome, DCRMeasurement) and outcome.estimate.quality == "valid"


def _measurement_time(outcome: DCRProvenanceOutcome) -> float:
    if isinstance(outcome, DCRMeasurement):
        return outcome.estimate.measurement_time_s
    return outcome.measurement_time_s


def _summaries(request: DCRRequest, outcomes: list[_PulseOutcome]) -> tuple[DCRSummary, ...]:
    grouped: dict[tuple[GroupValue, ...], list[_PulseOutcome]] = defaultdict(list)
    for item in outcomes:
        grouped[item.group].append(item)

    summaries: list[DCRSummary] = []
    # Each position holds one key's values, all strings or all cycle integers, so tuples compare.
    for group in sorted(grouped):
        group_values = tuple(
            DCRGroupValue(key=key, value=value)
            for key, value in zip(request.group_by, group, strict=True)
        )
        for measurement_time_s in request.method.measurement_times_s:
            at_time = [
                item
                for item in grouped[group]
                if _measurement_time(item.outcome) == measurement_time_s
            ]
            valid = [item.outcome for item in at_time if _is_valid(item.outcome)]
            estimates = [
                outcome.estimate for outcome in valid if isinstance(outcome, DCRMeasurement)
            ]
            area_specific = [
                estimate.area_specific_resistance_ohm_cm2
                for estimate in estimates
                if estimate.area_specific_resistance_ohm_cm2 is not None
            ]
            summaries.append(
                DCRSummary(
                    measurement_time_s=measurement_time_s,
                    group_values=group_values,
                    cells_analyzed=len(
                        {
                            item.cell.cell_id
                            for item in at_time
                            if item.cell is not None and _is_valid(item.outcome)
                        }
                    ),
                    pulses_analyzed=len(estimates),
                    pulses_excluded=len(at_time) - len(estimates),
                    median_resistance_ohm=median(e.resistance_ohm for e in estimates)
                    if estimates
                    else None,
                    median_area_specific_resistance_ohm_cm2=median(area_specific)
                    if area_specific
                    else None,
                )
            )
    return tuple(summaries)


def _pulse_diagnostics(outcomes: list[_PulseOutcome]) -> list[AnalysisWarning]:
    diagnostics: list[AnalysisWarning] = []
    for item in outcomes:
        outcome = item.outcome
        if isinstance(outcome, DCRMeasurement):
            segment_id = outcome.segments.pulse.segment_id
            warnings = outcome.estimate.diagnostics
        else:
            segment_id = outcome.segments.pulse.segment_id if outcome.segments else "unknown"
            warnings = outcome.diagnostics
        diagnostics.extend(
            warning.model_copy(
                update={
                    "message": f"At {_measurement_time(outcome):g} s: {warning.message}",
                    "affected_ids": (segment_id, *warning.affected_ids),
                }
            )
            for warning in warnings
        )
    return diagnostics


def _attempts_table(outcomes: list[_PulseOutcome]) -> pl.DataFrame:
    rows = []
    for item in outcomes:
        outcome = item.outcome
        segments = outcome.segments
        if isinstance(outcome, DCRMeasurement):
            estimate = outcome.estimate
            warnings = estimate.diagnostics
        else:
            estimate = None
            warnings = outcome.diagnostics
        rows.append(
            {
                "dataset_id": item.dataset.dataset_id,
                "dataset_revision": item.dataset.revision,
                "cell_id": item.cell.cell_id if item.cell is not None else None,
                "cycle_index": item.cycle_index,
                "pulse_segment_id": segments.pulse.segment_id if segments else None,
                "pulse_start_row": segments.pulse.start_row if segments else None,
                "pulse_stop_row_exclusive": segments.pulse.stop_row_exclusive if segments else None,
                "measurement_time_s": _measurement_time(outcome),
                "outcome": "estimate" if estimate is not None else "unavailable",
                "quality": estimate.quality if estimate is not None else None,
                "resistance_ohm": estimate.resistance_ohm if estimate is not None else None,
                "area_specific_resistance_ohm_cm2": estimate.area_specific_resistance_ohm_cm2
                if estimate is not None
                else None,
                "delta_voltage_v": estimate.delta_voltage_v if estimate is not None else None,
                "delta_current_a": estimate.delta_current_a if estimate is not None else None,
                "temperature_c": estimate.temperature_c if estimate is not None else None,
                "diagnostic_codes": ",".join(warning.code for warning in warnings),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "dataset_id": pl.String,
            "dataset_revision": pl.Int64,
            "cell_id": pl.String,
            "cycle_index": pl.Int64,
            "pulse_segment_id": pl.String,
            "pulse_start_row": pl.Int64,
            "pulse_stop_row_exclusive": pl.Int64,
            "measurement_time_s": pl.Float64,
            "outcome": pl.String,
            "quality": pl.String,
            "resistance_ohm": pl.Float64,
            "area_specific_resistance_ohm_cm2": pl.Float64,
            "delta_voltage_v": pl.Float64,
            "delta_current_a": pl.Float64,
            "temperature_c": pl.Float64,
            "diagnostic_codes": pl.String,
        },
    )


def analyze_dcr(
    request: DCRRequest,
    *,
    repo: BatteryRepository,
    context: ExecutionContext,
    artifact_store: ArtifactStore | None = None,
) -> DCRResult:
    """Estimate and summarize DC resistance for every pulse in the selected datasets.

    Each selected cycling dataset is read once and validated against cycling.v1. Pulses are
    detected with the request's segmentation settings and passed with their adjacent baseline to
    ``calculate_dcr``. A dataset that cannot be read, fails validation, or lacks a channel needed
    by a requested filter or grouping is excluded with a dataset-level diagnostic.
    """
    selected, diagnostics = _select_datasets(request, repo)
    if not selected and not diagnostics:
        diagnostics.append(
            _warning("no_matching_datasets", "No catalog datasets match the selection.")
        )

    evaluated: list[DatasetRef] = []
    outcomes: list[_PulseOutcome] = []
    for dataset, cell in selected:
        samples = _load_samples(dataset, repo)
        if isinstance(samples, AnalysisWarning):
            diagnostics.append(samples)
            continue
        evaluated.append(dataset)
        if reason := _missing_channel(request, samples, cell):
            diagnostics.append(
                _warning(
                    "filter_unavailable",
                    f"{dataset.dataset_id} cannot be evaluated: {reason}.",
                    dataset.dataset_id,
                )
            )
            continue
        active_area_cm2 = None
        if cell is not None and request.method.normalize_by_area:
            design = repo.get_design(cell.design_id, cell.design_revision)
            active_area_cm2 = design.positive_electrode.active_area_cm2
        dataset_outcomes, dataset_diagnostics = _analyze_dataset(
            request, dataset, cell, samples, active_area_cm2
        )
        outcomes.extend(dataset_outcomes)
        diagnostics.extend(dataset_diagnostics)

    if evaluated and not outcomes and not diagnostics:
        diagnostics.append(
            _warning("no_pulses_selected", "No detected pulse satisfies the selection filters.")
        )

    if request.include_diagnostics:
        diagnostics.extend(_pulse_diagnostics(outcomes))

    summaries = _summaries(request, outcomes)
    analyzed = sum(summary.pulses_analyzed for summary in summaries)
    excluded = sum(summary.pulses_excluded for summary in summaries)
    has_errors = any(d.severity == "error" for d in diagnostics)
    status: DCRStatus
    if analyzed == 0:
        status = "not_applicable"
        if not diagnostics:
            diagnostics.append(
                _warning("no_valid_estimates", "No pulse produced a valid DC resistance estimate.")
            )
    elif excluded or has_errors:
        status = "partial"
    else:
        status = "success"

    artifacts: tuple[ArtifactRef, ...] = ()
    if artifact_store is not None and outcomes:
        artifacts = (
            artifact_store.write_table(
                _attempts_table(outcomes),
                artifact_id=f"{context.analysis_id}/dcr-attempts",
                schema_version=DCR_ATTEMPTS_SCHEMA,
            ),
        )

    resolved_config, resolved_digest = serialize_resolved_config(request)
    provenance = AnalysisProvenance(
        analysis_id=context.analysis_id,
        tool_name=DCR_CAPABILITY.name,
        tool_version=DCR_CAPABILITY.version,
        method_name="dcr",
        method_version=request.method.method_version,
        code_revision=context.code_revision,
        input_datasets=tuple(evaluated),
        resolved_config=resolved_config,
        resolved_config_sha256=resolved_digest,
        environment_sha256=context.environment_sha256,
        executed_at=context.executed_at,
    )
    return DCRResult(
        status=status,
        summaries=summaries,
        diagnostics=tuple(diagnostics),
        artifacts=artifacts,
        provenance=provenance,
    )
