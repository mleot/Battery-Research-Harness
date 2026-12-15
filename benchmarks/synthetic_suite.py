"""Benchmark DCR and capacity against the synthetic suite and constructed failure cases.

Run from the repository root:

    python -m benchmarks.synthetic_suite /tmp/bench-synthetic-suite

The command generates the multi-cell suite and a catalog of deliberately flawed HPPC datasets in a
new directory, runs ``analyze_dcr`` and ``analyze_cycle_capacity``, compares each result with its
reference, prints a Markdown table, and exits non-zero on any failure.
"""

import argparse
import sys
from dataclasses import dataclass
from hashlib import file_digest
from math import expm1
from pathlib import Path

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.validation import CURRENT_COLUMN, CYCLING_SCHEMA_VERSION, VOLTAGE_COLUMN
from battery.domain.cell import Cell, CellDesign, ElectrodeDesign
from battery.domain.dataset import DatasetRef, DatasetSource, DatasetStorage
from battery.domain.protocol import Protocol
from battery.tools.handlers import analyze_cycle_capacity, analyze_dcr
from battery.tools.schemas import (
    CapacityRequest,
    CycleRange,
    DatasetSelection,
    DCRRequest,
    DCRResult,
    NumericRange,
)
from examples.synthetic_database import (
    _BASELINE_OCV_V,
    Circuit,
    Step,
    _cycling_frame,
    write_synthetic_database,
)

DCR_TOLERANCE_OHM = 1e-9
CAPACITY_TOLERANCE_AH = 1e-9
_FAILURE_CIRCUIT = Circuit(
    capacity_ah=2.3, r0_ohm=0.010, r1_ohm=0.024, tau_s=2.25, fade_per_cycle=0.0
)
_PULSE_CURRENT_A = -1.5


@dataclass(frozen=True)
class BenchmarkCase:
    """One comparison between a reference expectation and an observed result."""

    name: str
    expected: str
    observed: str
    passed: bool


def _analytic_dcr(circuit: Circuit, elapsed_s: float) -> float:
    return circuit.r0_ohm - circuit.r1_ohm * expm1(-elapsed_s / circuit.tau_s)


def _pulse_frame(
    *, rest_s: float = 5.0, pulse_s: float = 15.0, sample_interval_s: float = 0.1
) -> pl.DataFrame:
    steps = [
        Step(1, duration, current, _BASELINE_OCV_V, _BASELINE_OCV_V)
        for duration, current in ((rest_s, 0.0), (pulse_s, _PULSE_CURRENT_A), (10.0, 0.0))
        if duration > 0
    ]
    return _cycling_frame(_FAILURE_CIRCUIT, steps, sample_interval_s)


def _drifting_baseline_frame(nominal: pl.DataFrame, *, span_v: float = 0.006) -> pl.DataFrame:
    """Ramp pre-pulse baseline voltage linearly in [4.0, 5.0) s so its span exceeds 5 mV."""
    times = nominal.get_column("test_time_second").to_list()
    voltages = nominal.get_column(VOLTAGE_COLUMN).to_list()
    window_indices = [idx for idx, t in enumerate(times) if 4.0 - 1e-9 <= t < 5.0 - 1e-9]
    count = len(window_indices)
    for pos, idx in enumerate(window_indices):
        voltages[idx] += -span_v * (1.0 - pos / (count - 1))
    return nominal.with_columns(pl.Series(VOLTAGE_COLUMN, voltages))


def failure_frames() -> dict[str, pl.DataFrame]:
    """HPPC traces that each break one assumption or channel requirement of the DCR method."""
    nominal = _pulse_frame()
    return {
        "nominal": nominal,
        "truncated_pulse": _pulse_frame(pulse_s=8.0),
        "insufficient_sampling": _pulse_frame(sample_interval_s=1.0),
        "current_sign_error": nominal.with_columns(-pl.col(CURRENT_COLUMN)),
        "drifting_baseline": _drifting_baseline_frame(nominal),
        "unit_mismatch": nominal.with_columns(
            (pl.col(CURRENT_COLUMN) * 1000.0).alias("current_milliampere")
        ).drop(CURRENT_COLUMN),
        "missing_baseline": _pulse_frame(rest_s=0.0),
        "rest_only": _pulse_frame(rest_s=10.0, pulse_s=0.0).with_columns(
            pl.lit(0.0).alias(CURRENT_COLUMN), pl.lit(_BASELINE_OCV_V).alias(VOLTAGE_COLUMN)
        ),
        "missing_temperature": nominal.drop("ambient_temperature_celsius"),
        "missing_cycle": nominal.drop("cycle_count"),
    }


def write_failure_catalog(destination: Path) -> ParquetCatalog:
    """Write one specimen and HPPC dataset per failure frame into a new catalog."""
    destination.mkdir(parents=True, exist_ok=False)
    design = CellDesign(
        design_id="failure-design",
        revision=1,
        form_factor="pouch",
        negative_electrode=ElectrodeDesign(material_id="synthetic-negative"),
        positive_electrode=ElectrodeDesign(material_id="synthetic-positive"),
        nominal_capacity_ah=_FAILURE_CIRCUIT.capacity_ah,
        voltage_limits_v=(2.8, 4.2),
    )
    protocol = Protocol(
        protocol_id="failure-hppc",
        revision=1,
        name="Synthetic HPPC failure cases",
        family="hppc",
        target_temperature_c=25.0,
        procedure_ref="benchmarks/synthetic_suite.py",
    )
    cells, datasets = [], []
    for name, frame in failure_frames().items():
        cell = Cell(
            cell_id=f"failure-{name}",
            design_id=design.design_id,
            design_revision=design.revision,
            batch_id="failure-batch",
        )
        relative = Path("datasets", f"{cell.cell_id}.parquet")
        artifact_path = destination / relative
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(artifact_path, compression="zstd")
        with artifact_path.open("rb") as artifact:
            digest = file_digest(artifact, "sha256").hexdigest()
        cells.append(cell)
        datasets.append(
            DatasetRef(
                dataset_id=f"{cell.cell_id}-hppc",
                revision=1,
                modality="cycling",
                origin="simulated",
                source=DatasetSource(
                    cell_id=cell.cell_id,
                    protocol_id=protocol.protocol_id,
                    protocol_revision=protocol.revision,
                ),
                storage=DatasetStorage(
                    uri=relative.as_posix(),
                    content_sha256=digest,
                    schema_version=CYCLING_SCHEMA_VERSION,
                    row_count=frame.height,
                ),
            )
        )
    catalog = ParquetCatalog(
        designs=(design,), cells=tuple(cells), protocols=(protocol,), datasets=tuple(datasets)
    )
    (destination / "catalog.json").write_text(
        catalog.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return catalog


def _codes(result: DCRResult) -> set[str]:
    return {diagnostic.code for diagnostic in result.diagnostics}


def _dcr_reference_cases(suite: Path) -> list[BenchmarkCase]:
    repo = LocalParquetRepository(suite)
    truth = pl.read_csv(suite / "expected.csv").filter(pl.col("metric") == "dcr")
    result = analyze_dcr(
        DCRRequest(selection=DatasetSelection(protocol_family="hppc"), group_by=("cell",)),
        repo=repo,
        code_revision="benchmark",
    )
    observed = {
        (summary.group_values[0].value, summary.measurement_time_s): summary.median_resistance_ohm
        for summary in result.summaries
    }
    worst = 0.0
    missing = 0
    for row in truth.iter_rows(named=True):
        cell_id = row["dataset_id"].removesuffix("-hppc")
        value = observed.get((cell_id, row["measurement_time_s"]))
        if value is None:
            missing += 1
            continue
        worst = max(worst, abs(value - row["value"]))
    passed = result.status == "success" and missing == 0 and worst <= DCR_TOLERANCE_OHM
    return [
        BenchmarkCase(
            name=f"DCR reference ({truth.height} cell-time pairs)",
            expected=f"success, abs error <= {DCR_TOLERANCE_OHM:g} ohm",
            observed=f"{result.status}, max abs error {worst:.2e} ohm, {missing} missing",
            passed=passed,
        )
    ]


def _capacity_reference_cases(suite: Path) -> list[BenchmarkCase]:
    repo = LocalParquetRepository(suite)
    truth = pl.read_csv(suite / "expected.csv").filter(pl.col("metric") == "discharge_capacity")
    cases = []
    for lens in ("rate_capability", "aging"):
        result = analyze_cycle_capacity(
            CapacityRequest(lens=lens),
            repo=repo,
            code_revision="benchmark",
        )
        observed = {
            (record.segment.dataset.dataset_id, record.segment.cycle_index): (
                record.metrics.discharge_capacity_ah,
                record.usable,
            )
            for record in result.cycles
        }
        lens_truth = truth.filter(pl.col("dataset_id").str.ends_with(f"-{lens}"))
        worst = 0.0
        compared = 0
        unusable = 0
        for row in lens_truth.iter_rows(named=True):
            entry = observed.get((row["dataset_id"], row["cycle_index"]))
            if entry is None:
                worst = float("inf")
            else:
                value, usable = entry
                if not usable:
                    unusable += 1
                worst = max(worst, float("inf") if value is None else abs(value - row["value"]))
            compared += 1
        cases.append(
            BenchmarkCase(
                name=f"Discharge capacity, {lens} ({compared} cycles)",
                expected=f"success, abs error <= {CAPACITY_TOLERANCE_AH:g} Ah",
                observed=f"{result.status}, max abs error {worst:.2e} Ah, {unusable} unusable",
                passed=(
                    result.status == "success"
                    and compared > 0
                    and unusable == 0
                    and worst <= CAPACITY_TOLERANCE_AH
                ),
            )
        )
    return cases


def _failure_cases(failures: Path, suite: Path) -> list[BenchmarkCase]:
    repo = LocalParquetRepository(failures)
    cases = []

    def run(
        name: str,
        *,
        selection: DatasetSelection | None = None,
        group_by: tuple[str, ...] = (),
    ) -> DCRResult:
        base_selection = selection or DatasetSelection()
        merged = base_selection.model_copy(update={"cell_ids": (f"failure-{name}",)})
        return analyze_dcr(
            DCRRequest(selection=merged, group_by=group_by),  # type: ignore[arg-type]
            repo=repo,
            code_revision="benchmark",
        )

    nominal = run("nominal")
    nominal_error = max(
        abs(s.median_resistance_ohm - _analytic_dcr(_FAILURE_CIRCUIT, s.measurement_time_s))
        for s in nominal.summaries
        if s.median_resistance_ohm is not None
    )
    cases.append(
        BenchmarkCase(
            name="Nominal control pulse",
            expected="success, matches analytic RC",
            observed=f"{nominal.status}, max abs error {nominal_error:.2e} ohm",
            passed=nominal.status == "success" and nominal_error <= DCR_TOLERANCE_OHM,
        )
    )

    truncated = run("truncated_pulse")
    by_time = {s.measurement_time_s: s for s in truncated.summaries}
    cases.append(
        BenchmarkCase(
            name="Truncated pulse (8 s)",
            expected="partial; 0.1 and 1 s valid; 10 s truncated_pulse",
            observed=(
                f"{truncated.status}; valid at "
                f"{[t for t, s in by_time.items() if s.pulses_analyzed]}; "
                f"codes {sorted(_codes(truncated))}"
            ),
            passed=truncated.status == "partial"
            and by_time[0.1].pulses_analyzed == 1
            and by_time[1.0].pulses_analyzed == 1
            and by_time[10.0].pulses_excluded == 1
            and "truncated_pulse" in _codes(truncated),
        )
    )

    # Suspect-quality failures exclude estimates from summary medians while preserving diagnostics.
    for name, label, code in (
        ("current_sign_error", "Current sign error", "non_positive_resistance"),
        ("drifting_baseline", "Drifting baseline (6 mV)", "unstable_baseline"),
    ):
        result = run(name)
        all_excluded = bool(result.summaries) and all(
            s.pulses_analyzed == 0 and s.pulses_excluded == 1 and s.median_resistance_ohm is None
            for s in result.summaries
        )
        cases.append(
            BenchmarkCase(
                name=label,
                expected=f"not_applicable, {code}, suspect excluded",
                observed=f"{result.status}, {sorted(_codes(result))}",
                passed=result.status == "not_applicable"
                and code in _codes(result)
                and all_excluded,
            )
        )

    expectations = {
        "insufficient_sampling": ("Insufficient sampling (1 Hz)", "incomplete_baseline"),
        "unit_mismatch": ("Unit mismatch (current in mA)", "invalid_cycling_data"),
        "missing_baseline": ("Pulse with no preceding rest", "missing_baseline"),
        "rest_only": ("No pulses detected (rest-only trace)", "no_pulses_detected"),
    }
    for name, (label, code) in expectations.items():
        result = run(name)
        cases.append(
            BenchmarkCase(
                name=label,
                expected=f"not_applicable, {code}",
                observed=f"{result.status}, {sorted(_codes(result))}",
                passed=result.status == "not_applicable" and code in _codes(result),
            )
        )

    # Missing channels for requested filter or grouping
    missing_temp = run(
        "missing_temperature",
        selection=DatasetSelection(temperature_range_c=NumericRange(minimum=20.0, maximum=30.0)),
    )
    cases.append(
        BenchmarkCase(
            name="Missing channel (temperature_range_c)",
            expected="not_applicable, temperature_filter_unavailable",
            observed=f"{missing_temp.status}, {sorted(_codes(missing_temp))}",
            passed=missing_temp.status == "not_applicable"
            and "temperature_filter_unavailable" in _codes(missing_temp),
        )
    )

    missing_cycle_filter = run(
        "missing_cycle",
        selection=DatasetSelection(cycle_range=CycleRange(minimum=1, maximum=1)),
    )
    cases.append(
        BenchmarkCase(
            name="Missing channel (cycle_range)",
            expected="not_applicable, cycle_filter_unavailable",
            observed=f"{missing_cycle_filter.status}, {sorted(_codes(missing_cycle_filter))}",
            passed=missing_cycle_filter.status == "not_applicable"
            and "cycle_filter_unavailable" in _codes(missing_cycle_filter),
        )
    )

    missing_cycle_group = run("missing_cycle", group_by=("cycle",))
    cases.append(
        BenchmarkCase(
            name="Missing channel (group_by cycle)",
            expected="not_applicable, missing_group_key",
            observed=f"{missing_cycle_group.status}, {sorted(_codes(missing_cycle_group))}",
            passed=missing_cycle_group.status == "not_applicable"
            and "missing_group_key" in _codes(missing_cycle_group),
        )
    )

    suite_repo = LocalParquetRepository(suite)
    for family, expected_codes in (
        ("eis", {"unsupported_modality"}),
        ("rate_capability", {"incomplete_baseline", "missing_baseline"}),
    ):
        result = analyze_dcr(
            DCRRequest(selection=DatasetSelection(protocol_family=family)),
            repo=suite_repo,
            code_revision="benchmark",
        )
        cases.append(
            BenchmarkCase(
                name=f"Inapplicable request ({family} data)",
                expected=f"not_applicable, {sorted(expected_codes)}",
                observed=f"{result.status}, {sorted(_codes(result))}",
                passed=result.status == "not_applicable" and expected_codes <= _codes(result),
            )
        )
    return cases


def run_benchmarks(
    destination: Path, *, cells_per_design: int = 8, aging_cycles: int = 40
) -> list[BenchmarkCase]:
    """Generate fixtures under a new ``destination`` and evaluate every benchmark case."""
    suite = destination / "suite"
    failures = destination / "failures"
    destination.mkdir(parents=True, exist_ok=False)
    write_synthetic_database(suite, cells_per_design=cells_per_design, aging_cycles=aging_cycles)
    write_failure_catalog(failures)
    return [
        *_dcr_reference_cases(suite),
        *_capacity_reference_cases(suite),
        *_failure_cases(failures, suite),
    ]


def format_markdown(cases: list[BenchmarkCase]) -> str:
    """Format benchmark case outcomes as a Markdown summary table."""
    lines = ["| Case | Expected | Observed | Result |", "| --- | --- | --- | --- |"]
    lines.extend(
        f"| {case.name} | {case.expected} | {case.observed} | {'pass' if case.passed else 'FAIL'} |"
        for case in cases
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for generated fixtures")
    parser.add_argument("--cells-per-design", type=int, default=8)
    parser.add_argument("--aging-cycles", type=int, default=40)
    args = parser.parse_args()
    cases = run_benchmarks(
        args.destination, cells_per_design=args.cells_per_design, aging_cycles=args.aging_cycles
    )
    print(format_markdown(cases))
    return 0 if all(case.passed for case in cases) else 1


if __name__ == "__main__":
    sys.exit(main())
