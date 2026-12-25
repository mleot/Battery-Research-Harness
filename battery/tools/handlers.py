"""Concrete tool handlers bridging repositories, scientific kernels, and provenance."""

import platform
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from math import isfinite
from statistics import median
from uuid import uuid4

import polars as pl
import pydantic

from battery.data.repository import (
    ArtifactStore,
    BatteryRepository,
    DatasetPreparationError,
    RemoteDatasetSource,
)
from battery.data.validation import validate_cycling_data
from battery.domain.cell import Cell, CellDesign
from battery.domain.dataset import DatasetKey, DatasetRef, RemoteDatasetRef, archive_cell_id
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.protocol import ProtocolFamily
from battery.domain.provenance import (
    AnalysisProvenance,
    ArtifactRef,
    serialize_resolved_config,
)
from battery.science.capacity import calculate_cycle_capacity
from battery.science.resistance import (
    DCRMeasurement,
    DCRUnavailable,
    attach_dcr_provenance,
    calculate_dcr,
)
from battery.science.segmentation import (
    PulseSegments,
    SegmentationSpec,
    detect_cycles,
    detect_pulses,
)
from battery.tools.capabilities import CYCLE_CAPACITY_CAPABILITY, DCR_TOOL_CAPABILITY
from battery.tools.schemas import (
    AnalysisResultStatus,
    CapacityRequest,
    CapacityResult,
    CycleCapacityRecord,
    DatasetCatalogEntry,
    DatasetCatalogRequest,
    DatasetCatalogResult,
    DatasetSelection,
    DCRGroupKey,
    DCRGroupValue,
    DCRRequest,
    DCRResult,
    DCRResultStatus,
    DCRSummary,
    PrepareDatasetRequest,
    PrepareDatasetResult,
    RemoteDatasetCatalogEntry,
)

_TEMPERATURE_COLUMN = "ambient_temperature_celsius"
_CURRENT_COLUMN = "current_ampere"
_DCR_MEASUREMENTS_SCHEMA_VERSION = "dcr_measurements.v1"


@dataclass(frozen=True)
class _DatasetContext:
    dataset: DatasetRef
    cell: Cell | None
    design: CellDesign | None
    protocol_family: ProtocolFamily | None

    @property
    def cell_id(self) -> str | None:
        return self.cell.cell_id if self.cell else archive_cell_id(self.dataset.source.upstream)


@dataclass(frozen=True)
class _GroupedOutcome:
    group_values: tuple[DCRGroupValue, ...]
    cell_key: str
    outcome: DCRMeasurement | DCRUnavailable


def _environment_digest() -> str:
    fingerprint = (
        f"python={platform.python_version()};"
        f"polars={pl.__version__};"
        f"pydantic={pydantic.__version__}"
    )
    return sha256(fingerprint.encode("utf-8")).hexdigest()


def _filter_catalog_datasets(
    selection: DatasetSelection, repo: BatteryRepository, *, exact: DatasetKey | None = None
) -> list[_DatasetContext]:
    candidates = repo.list_datasets(
        protocol_family=selection.protocol_family,
        origin=selection.origin,
    )
    cell_filter = set(selection.cell_ids) if selection.cell_ids is not None else None
    design_filter = set(selection.design_ids) if selection.design_ids is not None else None
    run_filter = set(selection.test_run_ids) if selection.test_run_ids is not None else None

    matched: list[_DatasetContext] = []
    for dataset in candidates:
        if exact is not None and (dataset.dataset_id, dataset.revision) != (
            exact.dataset_id,
            exact.revision,
        ):
            continue
        if run_filter is not None and dataset.source.test_run_id not in run_filter:
            continue

        resolved_cell_id = dataset.source.cell_id
        protocol_family: ProtocolFamily | None = None
        if dataset.source.protocol_id is not None and dataset.source.protocol_revision is not None:
            protocol_family = repo.get_protocol(
                dataset.source.protocol_id, dataset.source.protocol_revision
            ).family
        if dataset.source.test_run_id is not None:
            run = repo.get_test_run(dataset.source.test_run_id)
            resolved_cell_id = resolved_cell_id or run.cell_id
            if protocol_family is None:
                protocol_family = repo.get_protocol(run.protocol_id, run.protocol_revision).family

        cell = repo.get_cell(resolved_cell_id) if resolved_cell_id is not None else None
        design = repo.get_design(cell.design_id, cell.design_revision) if cell is not None else None

        if (
            cell_filter is not None
            and (resolved_cell_id or archive_cell_id(dataset.source.upstream)) not in cell_filter
        ):
            continue
        if design_filter is not None and (design is None or design.design_id not in design_filter):
            continue

        matched.append(
            _DatasetContext(
                dataset=dataset,
                cell=cell,
                design=design,
                protocol_family=protocol_family,
            )
        )

    return matched


def _select_datasets(
    request: DCRRequest, repo: BatteryRepository
) -> tuple[list[_DatasetContext], list[AnalysisWarning]]:
    selected: list[_DatasetContext] = []
    diagnostics: list[AnalysisWarning] = []

    for ctx in _filter_catalog_datasets(request.selection, repo):
        if ctx.dataset.modality != "cycling":
            diagnostics.append(
                AnalysisWarning(
                    code="unsupported_modality",
                    severity="warning",
                    message=(
                        f"Dataset {ctx.dataset.dataset_id} (revision {ctx.dataset.revision}) has "
                        f"modality {ctx.dataset.modality!r}; DCR requires 'cycling'."
                    ),
                    affected_ids=(ctx.dataset.dataset_id,),
                )
            )
            continue
        selected.append(ctx)

    return selected, diagnostics


def _mean_temperature_c(samples: pl.DataFrame) -> float | None:
    if _TEMPERATURE_COLUMN not in samples.columns:
        return None
    raw = samples.get_column(_TEMPERATURE_COLUMN).to_list()
    finite_values = [float(v) for v in raw if v is not None and isfinite(v)]
    if not finite_values:
        return None
    return sum(finite_values) / len(finite_values)


def _resolve_group_values(
    group_by: tuple[DCRGroupKey, ...],
    *,
    context: _DatasetContext,
    segments: PulseSegments,
) -> tuple[DCRGroupValue, ...] | AnalysisWarning:
    values: list[DCRGroupValue] = []
    for key in group_by:
        if key == "cell":
            if context.cell_id is None:
                return AnalysisWarning(
                    code="missing_group_key",
                    severity="warning",
                    message=f"Cannot group by 'cell': dataset {context.dataset.dataset_id} has no cell_id.",
                    affected_ids=(segments.pulse.segment_id,),
                )
            values.append(DCRGroupValue(key="cell", value=context.cell_id))
        elif key == "design":
            if context.design is None:
                return AnalysisWarning(
                    code="missing_group_key",
                    severity="warning",
                    message=(
                        f"Cannot group by 'design': dataset {context.dataset.dataset_id} "
                        f"has no resolved cell design."
                    ),
                    affected_ids=(segments.pulse.segment_id,),
                )
            values.append(DCRGroupValue(key="design", value=context.design.design_id))
        elif key == "batch":
            if context.cell is None:
                return AnalysisWarning(
                    code="missing_group_key",
                    severity="warning",
                    message=(
                        f"Cannot group by 'batch': dataset {context.dataset.dataset_id} "
                        f"has no resolved cell."
                    ),
                    affected_ids=(segments.pulse.segment_id,),
                )
            values.append(DCRGroupValue(key="batch", value=context.cell.batch_id))
        elif key == "cycle":
            if segments.pulse.cycle_index is None:
                return AnalysisWarning(
                    code="missing_group_key",
                    severity="warning",
                    message=f"Cannot group by 'cycle': pulse {segments.pulse.segment_id} has no cycle_index.",
                    affected_ids=(segments.pulse.segment_id,),
                )
            values.append(DCRGroupValue(key="cycle", value=segments.pulse.cycle_index))
    return tuple(values)


def _group_sort_key(group_values: tuple[DCRGroupValue, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((gv.key, str(gv.value)) for gv in group_values)


def _build_summaries(
    grouped_outcomes: list[_GroupedOutcome],
    measurement_times_s: tuple[float, ...],
    *,
    normalize_by_area: bool,
) -> tuple[DCRSummary, ...]:
    buckets: dict[
        tuple[tuple[DCRGroupValue, ...], float],
        list[_GroupedOutcome],
    ] = defaultdict(list)
    seen_groups: set[tuple[DCRGroupValue, ...]] = set()

    for item in grouped_outcomes:
        seen_groups.add(item.group_values)
        elapsed_s = (
            item.outcome.estimate.measurement_time_s
            if isinstance(item.outcome, DCRMeasurement)
            else item.outcome.measurement_time_s
        )
        buckets[(item.group_values, elapsed_s)].append(item)

    summaries: list[DCRSummary] = []
    for group_values in sorted(seen_groups, key=_group_sort_key):
        for elapsed_s in measurement_times_s:
            entries = buckets.get((group_values, elapsed_s), [])
            if not entries:
                continue
            valid = [
                (entry.cell_key, entry.outcome.estimate)
                for entry in entries
                if isinstance(entry.outcome, DCRMeasurement)
                and entry.outcome.estimate.quality == "valid"
            ]
            resistances = [estimate.resistance_ohm for _, estimate in valid]
            asrs = (
                [
                    estimate.area_specific_resistance_ohm_cm2
                    for _, estimate in valid
                    if estimate.area_specific_resistance_ohm_cm2 is not None
                ]
                if normalize_by_area
                else []
            )
            summaries.append(
                DCRSummary(
                    measurement_time_s=elapsed_s,
                    group_values=group_values,
                    cells_analyzed=len({cell_key for cell_key, _ in valid}),
                    pulses_analyzed=len(valid),
                    pulses_excluded=len(entries) - len(valid),
                    median_resistance_ohm=median(resistances) if resistances else None,
                    median_area_specific_resistance_ohm_cm2=median(asrs) if asrs else None,
                )
            )
    return tuple(summaries)


def _persist_measurements_artifact(
    measurements: list[tuple[_DatasetContext, DCRMeasurement]],
    *,
    analysis_id: str,
    artifact_store: ArtifactStore,
) -> ArtifactRef:
    rows = [
        {
            "dataset_id": ctx.dataset.dataset_id,
            "dataset_revision": ctx.dataset.revision,
            "cell_id": ctx.cell_id,
            "design_id": ctx.design.design_id if ctx.design is not None else None,
            "batch_id": ctx.cell.batch_id if ctx.cell is not None else None,
            "pulse_segment_id": m.segments.pulse.segment_id,
            "cycle_index": m.segments.pulse.cycle_index,
            "measurement_time_s": m.estimate.measurement_time_s,
            "delta_voltage_v": m.estimate.delta_voltage_v,
            "delta_current_a": m.estimate.delta_current_a,
            "resistance_ohm": m.estimate.resistance_ohm,
            "area_specific_resistance_ohm_cm2": m.estimate.area_specific_resistance_ohm_cm2,
            "temperature_c": m.estimate.temperature_c,
            "quality": m.estimate.quality,
        }
        for ctx, m in measurements
    ]
    frame = pl.DataFrame(rows)
    buffer = BytesIO()
    frame.write_parquet(buffer, compression="zstd")
    return artifact_store.write_bytes(
        artifact_id=f"{analysis_id}-dcr-measurements",
        media_type="application/vnd.apache.parquet",
        data=buffer.getvalue(),
        schema_version=_DCR_MEASUREMENTS_SCHEMA_VERSION,
    )


def _filter_diagnostics(
    diagnostics: list[AnalysisWarning], *, include_diagnostics: bool
) -> tuple[AnalysisWarning, ...]:
    if include_diagnostics:
        return tuple(diagnostics)
    return tuple(d for d in diagnostics if d.severity == "error")


def _load_dcr_samples(
    dataset: DatasetRef, repo: BatteryRepository
) -> pl.DataFrame | AnalysisWarning:
    try:
        samples = repo.scan(dataset).collect()
        row_count = validate_cycling_data(samples.lazy())
        if row_count != dataset.storage.row_count:
            raise ValueError(
                f"catalog row count {dataset.storage.row_count} does not match {row_count} samples"
            )
    except (OSError, pl.exceptions.PolarsError) as error:
        return AnalysisWarning(
            code="dataset_unreadable",
            severity="error",
            message=f"Could not read {dataset.dataset_id} revision {dataset.revision}: {error}",
            affected_ids=(dataset.dataset_id,),
        )
    except ValueError as error:
        return AnalysisWarning(
            code="invalid_cycling_data",
            severity="error",
            message=f"{dataset.dataset_id} revision {dataset.revision} failed cycling checks: {error}",
            affected_ids=(dataset.dataset_id,),
        )
    return samples


def analyze_dcr(
    request: DCRRequest,
    *,
    repo: BatteryRepository,
    artifact_store: ArtifactStore | None = None,
    code_revision: str = "0.1.0",
) -> DCRResult:
    """Resolve datasets, detect pulses, estimate DC resistance, and return provenance-linked summaries."""
    analysis_id = f"dcr-{uuid4().hex[:12]}"
    resolved_config, resolved_config_sha256 = serialize_resolved_config(request)
    executed_at = datetime.now(UTC)

    selected_contexts, diagnostics = _select_datasets(request, repo)
    input_datasets = tuple(ctx.dataset for ctx in selected_contexts)

    if not selected_contexts:
        diagnostics.append(
            AnalysisWarning(
                code="no_matching_datasets",
                severity="error",
                message="No cycling datasets matched the requested selection.",
            )
        )
        provenance = AnalysisProvenance(
            analysis_id=analysis_id,
            tool_name=DCR_TOOL_CAPABILITY.name,
            tool_version=DCR_TOOL_CAPABILITY.version,
            method_name="dcr",
            method_version=request.method.method_version,
            code_revision=code_revision,
            input_datasets=input_datasets,
            resolved_config=resolved_config,
            resolved_config_sha256=resolved_config_sha256,
            environment_sha256=_environment_digest(),
            executed_at=executed_at,
        )
        return DCRResult(
            status="not_applicable",
            summaries=(),
            diagnostics=_filter_diagnostics(
                diagnostics, include_diagnostics=request.include_diagnostics
            ),
            artifacts=(),
            provenance=provenance,
        )

    grouped_outcomes: list[_GroupedOutcome] = []
    persisted_rows: list[tuple[_DatasetContext, DCRMeasurement]] = []
    had_dataset_gap = any(d.code == "unsupported_modality" for d in diagnostics)

    for ctx in selected_contexts:
        samples = _load_dcr_samples(ctx.dataset, repo)
        if isinstance(samples, AnalysisWarning):
            diagnostics.append(samples)
            had_dataset_gap = True
            continue
        pulses = detect_pulses(samples, dataset=ctx.dataset, spec=request.segmentation)
        if not pulses:
            had_dataset_gap = True
            diagnostics.append(
                AnalysisWarning(
                    code="no_pulses_detected",
                    severity="warning",
                    message=(
                        f"No current pulses meeting segmentation criteria were detected in "
                        f"dataset {ctx.dataset.dataset_id} (revision {ctx.dataset.revision})."
                    ),
                    affected_ids=(ctx.dataset.dataset_id,),
                )
            )
            continue

        active_area_cm2 = (
            ctx.design.positive_electrode.active_area_cm2 if ctx.design is not None else None
        )
        cell_key = ctx.cell_id or ctx.dataset.dataset_id

        for seg in pulses:
            if request.selection.cycle_range is not None:
                cycle_index = seg.pulse.cycle_index
                if cycle_index is None:
                    had_dataset_gap = True
                    diagnostics.append(
                        AnalysisWarning(
                            code="cycle_filter_unavailable",
                            severity="warning",
                            message=(
                                f"Pulse {seg.pulse.segment_id} has no cycle_index to evaluate "
                                f"cycle_range."
                            ),
                            affected_ids=(seg.pulse.segment_id,),
                        )
                    )
                    continue
                if not (
                    request.selection.cycle_range.minimum
                    <= cycle_index
                    <= request.selection.cycle_range.maximum
                ):
                    continue

            pulse_df = samples.slice(
                seg.pulse.start_row, seg.pulse.stop_row_exclusive - seg.pulse.start_row
            )
            if request.selection.temperature_range_c is not None:
                mean_temp_c = _mean_temperature_c(pulse_df)
                if mean_temp_c is None:
                    had_dataset_gap = True
                    diagnostics.append(
                        AnalysisWarning(
                            code="temperature_filter_unavailable",
                            severity="warning",
                            message=(
                                f"Pulse {seg.pulse.segment_id} has no temperature data to evaluate "
                                f"temperature_range_c."
                            ),
                            affected_ids=(seg.pulse.segment_id,),
                        )
                    )
                    continue
                if not (
                    request.selection.temperature_range_c.minimum
                    <= mean_temp_c
                    <= request.selection.temperature_range_c.maximum
                ):
                    continue

            group_values = _resolve_group_values(request.group_by, context=ctx, segments=seg)
            if isinstance(group_values, AnalysisWarning):
                had_dataset_gap = True
                diagnostics.append(group_values)
                continue

            baseline_df = (
                samples.slice(
                    seg.baseline.start_row,
                    seg.baseline.stop_row_exclusive - seg.baseline.start_row,
                )
                if seg.baseline is not None
                else None
            )
            attempts = calculate_dcr(
                pulse_df,
                baseline_samples=baseline_df,
                spec=request.method,
                active_area_cm2=active_area_cm2,
            )
            outcomes = attach_dcr_provenance(attempts, segments=seg)

            for outcome in outcomes:
                grouped_outcomes.append(
                    _GroupedOutcome(
                        group_values=group_values,
                        cell_key=cell_key,
                        outcome=outcome,
                    )
                )
                if isinstance(outcome, DCRMeasurement):
                    persisted_rows.append((ctx, outcome))
                    diagnostics.extend(outcome.estimate.diagnostics)
                else:
                    diagnostics.extend(outcome.diagnostics)

    summaries = _build_summaries(
        grouped_outcomes,
        request.method.measurement_times_s,
        normalize_by_area=request.method.normalize_by_area,
    )
    status: DCRResultStatus
    if not any(summary.pulses_analyzed for summary in summaries):
        status = "not_applicable"
        if (
            persisted_rows
            and not request.include_diagnostics
            and not any(diagnostic.severity == "error" for diagnostic in diagnostics)
        ):
            diagnostics.append(
                AnalysisWarning(
                    code="no_valid_estimates",
                    severity="error",
                    message="Every computed resistance estimate is suspect.",
                )
            )
    elif had_dataset_gap or any(summary.pulses_excluded for summary in summaries):
        status = "partial"
    else:
        status = "success"

    artifacts: tuple[ArtifactRef, ...] = ()
    if artifact_store is not None and persisted_rows:
        artifacts = (
            _persist_measurements_artifact(
                persisted_rows,
                analysis_id=analysis_id,
                artifact_store=artifact_store,
            ),
        )

    provenance = AnalysisProvenance(
        analysis_id=analysis_id,
        tool_name=DCR_TOOL_CAPABILITY.name,
        tool_version=DCR_TOOL_CAPABILITY.version,
        method_name="dcr",
        method_version=request.method.method_version,
        code_revision=code_revision,
        input_datasets=input_datasets,
        resolved_config=resolved_config,
        resolved_config_sha256=resolved_config_sha256,
        environment_sha256=_environment_digest(),
        executed_at=executed_at,
    )

    return DCRResult(
        status=status,
        summaries=summaries,
        diagnostics=_filter_diagnostics(
            diagnostics, include_diagnostics=request.include_diagnostics
        ),
        artifacts=artifacts,
        provenance=provenance,
    )


def _capacity_diagnostic(code: str, message: str, affected_id: str) -> AnalysisWarning:
    return AnalysisWarning(
        code=code, severity="warning", message=message, affected_ids=(affected_id,)
    )


def _capacity_for_dataset(
    request: CapacityRequest, *, ctx: _DatasetContext, repo: BatteryRepository
) -> tuple[list[CycleCapacityRecord], list[AnalysisWarning]]:
    dataset = ctx.dataset
    if dataset.modality != "cycling":
        return [], [
            _capacity_diagnostic(
                "unsupported_modality", "Capacity requires cycling data.", dataset.dataset_id
            )
        ]

    try:
        samples = repo.scan(dataset).collect()
        segments = detect_cycles(
            samples,
            dataset=dataset,
            spec=SegmentationSpec(current_threshold_a=request.method.current_threshold_a),
        )
    except (ValueError, pl.exceptions.PolarsError) as error:
        return [], [_capacity_diagnostic("invalid_cycling_data", str(error), dataset.dataset_id)]
    if not segments:
        return [], [
            _capacity_diagnostic("no_cycles", "No cycling intervals detected.", dataset.dataset_id)
        ]

    nominal_capacity_ah = request.nominal_capacity_ah
    if request.lens == "rate_capability" and nominal_capacity_ah is None and ctx.design:
        nominal_capacity_ah = ctx.design.nominal_capacity_ah
    currents = samples.get_column(_CURRENT_COLUMN)
    cycle_range = request.selection.cycle_range
    temperature_range = request.selection.temperature_range_c
    records = []
    diagnostics = []
    for segment in segments:
        if cycle_range is not None and (
            segment.cycle_index is None
            or not cycle_range.minimum <= segment.cycle_index <= cycle_range.maximum
        ):
            continue
        start, stop = segment.start_row, segment.stop_row_exclusive
        cycle_samples = samples.slice(start, stop - start)
        if temperature_range is not None:
            temperature_c = _mean_temperature_c(cycle_samples)
            if temperature_c is None:
                diagnostics.append(
                    _capacity_diagnostic(
                        "temperature_filter_unavailable",
                        "Cycle has no ambient temperature data.",
                        segment.segment_id,
                    )
                )
                continue
            if not temperature_range.minimum <= temperature_c <= temperature_range.maximum:
                continue
        metrics = calculate_cycle_capacity(
            cycle_samples,
            spec=request.method,
            at_trace_start=start == 0,
            at_trace_end=stop == samples.height,
            previous_current_a=currents[start - 1] if start > 0 else None,
            next_current_a=currents[stop] if stop < samples.height else None,
            nominal_capacity_ah=nominal_capacity_ah,
        )
        usable = metrics.discharge_capacity_ah is not None and (
            request.lens == "rate_capability" or metrics.charge_capacity_ah is not None
        )
        records.append(CycleCapacityRecord(segment=segment, metrics=metrics, usable=usable))
    return records, diagnostics


def _find_local_dataset(
    repo: BatteryRepository, dataset_id: str, revision: int
) -> DatasetRef | None:
    try:
        return repo.get_dataset(dataset_id, revision)
    except KeyError:
        return None


def _remote_matches(dataset: RemoteDatasetRef, selection: DatasetSelection) -> bool:
    return (
        (selection.cell_ids is None or archive_cell_id(dataset.upstream) in selection.cell_ids)
        and selection.design_ids is None
        and selection.protocol_family in (None, dataset.protocol_family)
        and selection.origin in (None, dataset.origin)
        and (selection.test_run_ids is None or dataset.test_run_id in selection.test_run_ids)
    )


def prepare_dataset(
    request: PrepareDatasetRequest,
    *,
    repo: BatteryRepository,
    remote: RemoteDatasetSource | None = None,
) -> PrepareDatasetResult:
    """Verify a local revision or materialize a configured remote revision."""
    dataset = _find_local_dataset(repo, request.dataset_id, request.revision)
    try:
        if dataset is not None:
            repo.verify_dataset(dataset)
            return PrepareDatasetResult(status="ready", dataset=dataset)
        if remote is not None and (request.dataset_id, request.revision) == (
            remote.dataset.dataset_id,
            remote.dataset.revision,
        ):
            prepared = remote.prepare().get_dataset(request.dataset_id, request.revision)
            return PrepareDatasetResult(status="ready", dataset=prepared)
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        return PrepareDatasetResult(
            status="unavailable",
            diagnostics=(
                AnalysisWarning(
                    code="dataset_preparation_failed",
                    severity="error",
                    message=str(error),
                    affected_ids=(request.dataset_id,),
                ),
            ),
        )
    return PrepareDatasetResult(
        status="not_found",
        diagnostics=(
            AnalysisWarning(
                code="dataset_not_found",
                severity="error",
                message=f"No configured dataset matches {request.dataset_id} revision {request.revision}.",
                affected_ids=(request.dataset_id,),
            ),
        ),
    )


def analyze_cycle_capacity(
    request: CapacityRequest,
    *,
    repo: BatteryRepository,
    code_revision: str = "0.1.0",
    remote: RemoteDatasetSource | None = None,
) -> CapacityResult:
    """Report one row per selected cycle, with lens-specific applicability."""
    selection = request.selection.model_copy(update={"protocol_family": request.lens})
    resolved_config, config_sha256 = serialize_resolved_config(
        request.model_copy(update={"selection": selection})
    )
    exact = request.dataset
    diagnostics: list[AnalysisWarning] = []
    if (
        exact is not None
        and remote is not None
        and (exact.dataset_id, exact.revision)
        == (remote.dataset.dataset_id, remote.dataset.revision)
        and _remote_matches(remote.dataset, selection)
        and _find_local_dataset(repo, exact.dataset_id, exact.revision) is None
    ):
        try:
            repo = remote.prepare()
        except DatasetPreparationError as error:
            diagnostics.append(
                _capacity_diagnostic("dataset_preparation_failed", str(error), exact.dataset_id)
            )
    contexts = _filter_catalog_datasets(selection, repo, exact=exact)
    cycles: list[CycleCapacityRecord] = []
    for ctx in contexts:
        records, dataset_diagnostics = _capacity_for_dataset(request, ctx=ctx, repo=repo)
        cycles.extend(records)
        diagnostics.extend(dataset_diagnostics)
    if not cycles and not diagnostics:
        diagnostics.append(
            _capacity_diagnostic(
                "no_matching_cycles", "No cycles matched the selection.", request.lens
            )
        )

    status: AnalysisResultStatus
    if not any(cycle.usable for cycle in cycles):
        status = "not_applicable"
    elif diagnostics or not all(cycle.usable for cycle in cycles):
        status = "partial"
    else:
        status = "success"

    return CapacityResult(
        lens=request.lens,
        status=status,
        cycles=tuple(cycles),
        diagnostics=tuple(diagnostics),
        provenance=AnalysisProvenance(
            analysis_id=f"capacity-{uuid4().hex[:12]}",
            tool_name=CYCLE_CAPACITY_CAPABILITY.name,
            tool_version=CYCLE_CAPACITY_CAPABILITY.version,
            method_name="cycle_capacity",
            method_version=request.method.method_version,
            code_revision=code_revision,
            input_datasets=tuple(ctx.dataset for ctx in contexts),
            resolved_config=resolved_config,
            resolved_config_sha256=config_sha256,
            environment_sha256=_environment_digest(),
            executed_at=datetime.now(UTC),
        ),
    )


def list_datasets(
    request: DatasetCatalogRequest,
    *,
    repo: BatteryRepository,
    remote: RemoteDatasetSource | None = None,
) -> DatasetCatalogResult:
    """Discover cataloged datasets matching selection filters without opening measurement files."""
    entries = tuple(
        DatasetCatalogEntry(
            dataset=ctx.dataset,
            cell_id=ctx.cell_id,
            design_id=ctx.design.design_id if ctx.design is not None else None,
            batch_id=ctx.cell.batch_id if ctx.cell is not None else None,
            protocol_family=ctx.protocol_family,
        )
        for ctx in _filter_catalog_datasets(request.selection, repo)
    )
    if (
        remote is not None
        and _remote_matches(remote.dataset, request.selection)
        and _find_local_dataset(repo, remote.dataset.dataset_id, remote.dataset.revision) is None
    ):
        entries = (
            *entries,
            RemoteDatasetCatalogEntry(
                dataset=remote.dataset, status="cached" if remote.is_cached() else "remote"
            ),
        )
    return DatasetCatalogResult(datasets=entries, total_count=len(entries))
