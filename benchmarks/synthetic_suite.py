"""Benchmark DCR and capacity against the synthetic suite and constructed failure cases.

Run from the repository root:

    python -m benchmarks.synthetic_suite examples/generated/benchmark-run

The command generates the multi-cell suite and a catalog of deliberately flawed HPPC datasets in a
new directory, runs the registered ``analyze_dcr`` tool and ``calculate_cycle_metrics``, compares
each result with its reference, prints a Markdown table, and exits non-zero on any failure.
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import file_digest
from math import expm1
from pathlib import Path

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.validation import CURRENT_COLUMN, CYCLING_SCHEMA_VERSION
from battery.domain.cell import Cell, CellDesign, ElectrodeDesign
from battery.domain.dataset import DatasetRef
from battery.domain.protocol import Protocol
from battery.domain.provenance import ExecutionContext
from battery.science.capacity import CapacitySpec, calculate_cycle_metrics
from battery.tools.handlers import analyze_dcr
from battery.tools.schemas import DatasetSelection, DCRRequest, DCRResult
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


def _context(label: str) -> ExecutionContext:
    return ExecutionContext(
        analysis_id=f"benchmark-{label}",
        code_revision="benchmark",
        environment_sha256="0" * 64,
        executed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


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


def failure_frames() -> dict[str, pl.DataFrame]:
    """HPPC traces that each break one assumption of the DCR method."""
    nominal = _pulse_frame()
    return {
        "nominal": nominal,
        "truncated_pulse": _pulse_frame(pulse_s=8.0),
        "insufficient_sampling": _pulse_frame(sample_interval_s=1.0),
        "current_sign_error": nominal.with_columns(-pl.col(CURRENT_COLUMN)),
        "unit_mismatch": nominal.with_columns(
            (pl.col(CURRENT_COLUMN) * 1000.0).alias("current_milliampere")
        ).drop(CURRENT_COLUMN),
        "missing_baseline": _pulse_frame(rest_s=0.0),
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
        (destination / relative).parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(destination / relative)
        with (destination / relative).open("rb") as artifact:
            digest = file_digest(artifact, "sha256").hexdigest()
        cells.append(cell)
        datasets.append(
            DatasetRef(
                dataset_id=f"{cell.cell_id}-hppc",
                revision=1,
                modality="cycling",
                origin="simulated",
                cell_id=cell.cell_id,
                protocol_id=protocol.protocol_id,
                protocol_revision=protocol.revision,
                storage_uri=relative.as_posix(),
                content_sha256=digest,
                schema_version=CYCLING_SCHEMA_VERSION,
                row_count=frame.height,
            )
        )
    catalog = ParquetCatalog(
        designs=(design,), cells=tuple(cells), protocols=(protocol,), datasets=tuple(datasets)
    )
    (destination / "catalog.json").write_text(catalog.model_dump_json(indent=2) + "\n")
    return catalog


def _codes(result: DCRResult) -> set[str]:
    return {diagnostic.code for diagnostic in result.diagnostics}


def _dcr_reference_cases(suite: Path) -> list[BenchmarkCase]:
    repo = LocalParquetRepository(suite)
    truth = pl.read_csv(suite / "expected.csv").filter(pl.col("metric") == "dcr")
    result = analyze_dcr(
        DCRRequest(selection=DatasetSelection(protocol_family="hppc"), group_by=("cell",)),
        repo=repo,
        context=_context("dcr-reference"),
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
    for family in ("rate_capability", "aging"):
        worst = 0.0
        compared = 0
        for dataset in repo.list_datasets(protocol_family=family):
            metrics = {
                m.cycle_index: m.discharge_capacity_ah
                for m in calculate_cycle_metrics(repo.scan(dataset).collect(), spec=CapacitySpec())
            }
            for row in truth.filter(pl.col("dataset_id") == dataset.dataset_id).iter_rows(
                named=True
            ):
                value = metrics.get(row["cycle_index"])
                worst = max(worst, float("inf") if value is None else abs(value - row["value"]))
                compared += 1
        cases.append(
            BenchmarkCase(
                name=f"Discharge capacity, {family} ({compared} cycles)",
                expected=f"abs error <= {CAPACITY_TOLERANCE_AH:g} Ah",
                observed=f"max abs error {worst:.2e} Ah",
                passed=compared > 0 and worst <= CAPACITY_TOLERANCE_AH,
            )
        )
    return cases


def _failure_cases(failures: Path, suite: Path) -> list[BenchmarkCase]:
    repo = LocalParquetRepository(failures)
    cases = []

    def run(name: str) -> DCRResult:
        return analyze_dcr(
            DCRRequest(selection=DatasetSelection(cell_ids=(f"failure-{name}",))),
            repo=repo,
            context=_context(name),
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

    expectations = {
        "insufficient_sampling": ("Insufficient sampling (1 Hz)", "incomplete_baseline"),
        "current_sign_error": ("Current sign error", "non_positive_resistance"),
        "unit_mismatch": ("Unit mismatch (current in mA)", "invalid_cycling_data"),
        "missing_baseline": ("Pulse with no preceding rest", "missing_baseline"),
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

    suite_repo = LocalParquetRepository(suite)
    for family, code in (
        ("eis", "unsupported_modality"),
        ("rate_capability", "no_pulses_detected"),
    ):
        result = analyze_dcr(
            DCRRequest(selection=DatasetSelection(protocol_family=family)),
            repo=suite_repo,
            context=_context(f"inapplicable-{family}"),
        )
        cases.append(
            BenchmarkCase(
                name=f"Inapplicable request ({family} data)",
                expected=f"not_applicable, {code}",
                observed=f"{result.status}, {sorted(_codes(result))}",
                passed=result.status == "not_applicable" and _codes(result) == {code},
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
