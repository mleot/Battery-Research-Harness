"""Verify DCR tool contracts, the analyze_dcr handler, the registry, and runtime wiring."""

import unittest
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from pydantic import ValidationError

from battery.data.adapters.local_artifacts import LocalArtifactStore
from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.validation import CYCLING_REQUIRED_COLUMNS, CYCLING_SCHEMA_VERSION
from battery.domain.cell import Cell, CellDesign, ElectrodeDesign
from battery.domain.dataset import DatasetRef
from battery.domain.protocol import Protocol
from battery.domain.provenance import ExecutionContext, canonical_config_sha256
from battery.science.resistance import DCRSpec
from battery.tools.capabilities import DCR_CAPABILITY
from battery.tools.handlers import analyze_dcr
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.runtime import build_registry, capture_execution_context
from battery.tools.schemas import (
    CycleRange,
    DatasetSelection,
    DCRGroupValue,
    DCRRequest,
    DCRResult,
    DCRSummary,
    NumericRange,
)
from benchmarks.synthetic_suite import _pulse_frame
from examples.synthetic_database import write_synthetic_database

_CONTEXT = ExecutionContext(
    analysis_id="test-analysis",
    code_revision="test",
    environment_sha256="1" * 64,
    executed_at=datetime(2026, 1, 1, tzinfo=UTC),
)


def _write_catalog(
    root: Path, frames: dict[str, pl.DataFrame], *, active_area_cm2: float | None = None
) -> LocalParquetRepository:
    """One design and HPPC protocol; a key starting with 'orphan' has no cell metadata."""
    root.mkdir(parents=True)
    design = CellDesign(
        design_id="design",
        revision=1,
        form_factor="pouch",
        negative_electrode=ElectrodeDesign(material_id="neg"),
        positive_electrode=ElectrodeDesign(material_id="pos", active_area_cm2=active_area_cm2),
        nominal_capacity_ah=2.3,
        voltage_limits_v=(2.8, 4.2),
    )
    protocol = Protocol(
        protocol_id="hppc",
        revision=1,
        name="HPPC",
        family="hppc",
        target_temperature_c=25.0,
        procedure_ref="tests",
    )
    cells, datasets = [], []
    for name, frame in frames.items():
        path = root / f"{name}.parquet"
        frame.write_parquet(path)
        with path.open("rb") as artifact:
            digest = file_digest(artifact, "sha256").hexdigest()
        cell_id = None if name.startswith("orphan") else name
        if cell_id is not None:
            cells.append(
                Cell(cell_id=cell_id, design_id="design", design_revision=1, batch_id="batch")
            )
        datasets.append(
            DatasetRef(
                dataset_id=f"{name}-hppc",
                revision=1,
                modality="cycling",
                origin="experimental",
                cell_id=cell_id,
                protocol_id="hppc",
                protocol_revision=1,
                storage_uri=path.name,
                content_sha256=digest,
                schema_version=CYCLING_SCHEMA_VERSION,
                row_count=frame.height,
            )
        )
    catalog = ParquetCatalog(
        designs=(design,), cells=tuple(cells), protocols=(protocol,), datasets=tuple(datasets)
    )
    (root / "catalog.json").write_text(catalog.model_dump_json())
    return LocalParquetRepository(root)


class DCRSchemaTests(unittest.TestCase):
    def test_ranges_and_selection_validate_bounds_and_duplicates(self) -> None:
        self.assertTrue(NumericRange(minimum=20.0, maximum=30.0).contains(25.0))
        self.assertTrue(CycleRange(minimum=1, maximum=1).contains(1))
        with self.assertRaises(ValidationError):
            NumericRange(minimum=1.0, maximum=0.0)
        with self.assertRaises(ValidationError):
            NumericRange(minimum=0.0, maximum=float("inf"))
        with self.assertRaises(ValidationError):
            CycleRange(minimum=-1, maximum=3)
        with self.assertRaises(ValidationError):
            CycleRange(minimum=1.0, maximum=3)
        with self.assertRaises(ValidationError):
            DatasetSelection(cell_ids=("a", "a"))
        with self.assertRaises(ValidationError):
            DatasetSelection(cell_ids=())
        with self.assertRaises(ValidationError):
            DCRRequest(group_by=("cell", "cell"))
        with self.assertRaises(ValidationError):
            DCRRequest(group_by=("soc",))
        with self.assertRaises(ValidationError):
            DCRRequest(method=DCRSpec(measurement_times_s=(1.0, 1.0)))

    def test_group_values_match_their_key(self) -> None:
        DCRGroupValue(key="cycle", value=3)
        DCRGroupValue(key="cell", value="c1")
        with self.assertRaises(ValidationError):
            DCRGroupValue(key="cycle", value="3")
        with self.assertRaises(ValidationError):
            DCRGroupValue(key="design", value=3)

    def test_summary_and_result_invariants(self) -> None:
        with self.assertRaises(ValidationError):
            DCRSummary(
                measurement_time_s=10.0, cells_analyzed=0, pulses_analyzed=1, pulses_excluded=0
            )
        with self.assertRaises(ValidationError):
            DCRSummary(
                measurement_time_s=10.0,
                cells_analyzed=2,
                pulses_analyzed=1,
                pulses_excluded=0,
                median_resistance_ohm=0.01,
            )
        provenance = analyze_dcr(DCRRequest(), repo=_EmptyRepository(), context=_CONTEXT).provenance
        with self.assertRaises(ValidationError):
            DCRResult(status="not_applicable", provenance=provenance)
        with self.assertRaises(ValidationError):
            DCRResult(status="success", provenance=provenance)

    def test_capability_columns_match_cycling_schema(self) -> None:
        self.assertEqual(set(DCR_CAPABILITY.required_columns), set(CYCLING_REQUIRED_COLUMNS))


class _EmptyRepository:
    def list_datasets(self, **_: object) -> tuple[DatasetRef, ...]:
        return ()


class AnalyzeDCRSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = TemporaryDirectory()
        cls.root = Path(cls._temporary.name) / "suite"
        write_synthetic_database(cls.root, cells_per_design=2, aging_cycles=2)
        cls.repo = LocalParquetRepository(cls.root)
        cls.truth = pl.read_csv(cls.root / "expected.csv").filter(pl.col("metric") == "dcr")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def _hppc(self, **request: object) -> DCRResult:
        return analyze_dcr(
            DCRRequest(selection=DatasetSelection(protocol_family="hppc"), **request),
            repo=self.repo,
            context=_CONTEXT,
        )

    def test_grouped_by_cell_matches_reference_values(self) -> None:
        result = self._hppc(group_by=("cell",))
        self.assertEqual(result.status, "success")
        self.assertEqual(result.diagnostics, ())
        self.assertEqual(len(result.summaries), 6 * 3)
        for summary in result.summaries:
            (group,) = summary.group_values
            expected = self.truth.filter(
                (pl.col("dataset_id") == f"{group.value}-hppc")
                & (pl.col("measurement_time_s") == summary.measurement_time_s)
            ).item(0, "value")
            self.assertAlmostEqual(summary.median_resistance_ohm, expected, delta=1e-9)
            self.assertEqual((summary.cells_analyzed, summary.pulses_excluded), (1, 0))
        self.assertEqual(len(result.provenance.input_datasets), 6)
        self.assertEqual(result.provenance.tool_name, "analyze_dcr")

    def test_design_and_cycle_grouping(self) -> None:
        result = self._hppc(group_by=("design", "cycle"))
        groups = {tuple(v.value for v in s.group_values) for s in result.summaries}
        self.assertEqual(groups, {(f"suite-design-{i}", 1) for i in (1, 2, 3)})
        self.assertTrue(all(s.cells_analyzed == 2 for s in result.summaries))
        overall = self._hppc()
        self.assertEqual([s.pulses_analyzed for s in overall.summaries], [6, 6, 6])
        self.assertEqual(overall.summaries[0].group_values, ())

    def test_catalog_and_in_data_filters(self) -> None:
        result = analyze_dcr(
            DCRRequest(
                selection=DatasetSelection(
                    protocol_family="hppc",
                    design_ids=("suite-design-2",),
                    cycle_range=CycleRange(minimum=1, maximum=1),
                    temperature_range_c=NumericRange(minimum=20.0, maximum=30.0),
                ),
                group_by=("cell",),
            ),
            repo=self.repo,
            context=_CONTEXT,
        )
        self.assertEqual(
            {s.group_values[0].value for s in result.summaries},
            {"suite-cell-2-01", "suite-cell-2-02"},
        )
        filtered_out = analyze_dcr(
            DCRRequest(
                selection=DatasetSelection(
                    protocol_family="hppc", cycle_range=CycleRange(minimum=2, maximum=5)
                )
            ),
            repo=self.repo,
            context=_CONTEXT,
        )
        self.assertEqual(filtered_out.status, "not_applicable")
        self.assertEqual({d.code for d in filtered_out.diagnostics}, {"no_pulses_selected"})
        unmatched = analyze_dcr(
            DCRRequest(selection=DatasetSelection(cell_ids=("unknown",))),
            repo=self.repo,
            context=_CONTEXT,
        )
        self.assertEqual(unmatched.status, "not_applicable")
        self.assertEqual(unmatched.diagnostics[0].code, "no_matching_datasets")
        self.assertEqual(unmatched.provenance.input_datasets, ())

    def test_unfiltered_request_reports_inapplicable_datasets_and_stays_partial(self) -> None:
        result = analyze_dcr(DCRRequest(), repo=self.repo, context=_CONTEXT)
        self.assertEqual(result.status, "partial")
        codes = {d.code for d in result.diagnostics}
        self.assertEqual(codes, {"unsupported_modality", "no_pulses_detected"})
        self.assertEqual(sum(s.pulses_analyzed for s in result.summaries), 18)

    def test_measurement_time_change_is_visible_in_summaries_and_digest(self) -> None:
        default = self._hppc()
        changed = self._hppc(method=DCRSpec(measurement_times_s=(5.0,)))
        self.assertEqual([s.measurement_time_s for s in changed.summaries], [5.0])
        self.assertNotEqual(
            default.provenance.resolved_config_sha256, changed.provenance.resolved_config_sha256
        )
        self.assertEqual(
            changed.provenance.resolved_config_sha256,
            canonical_config_sha256(changed.provenance.resolved_config),
        )
        self.assertEqual(changed.provenance.resolved_config["method"]["measurement_times_s"], [5.0])

    def test_area_normalization_requires_design_area(self) -> None:
        result = self._hppc(method=DCRSpec(normalize_by_area=True))
        self.assertEqual(result.status, "not_applicable")
        self.assertIn("missing_active_area", {d.code for d in result.diagnostics})

    def test_artifact_table_records_every_attempt(self) -> None:
        store_root = Path(self.enterContext(TemporaryDirectory()))
        result = analyze_dcr(
            DCRRequest(selection=DatasetSelection(protocol_family="hppc")),
            repo=self.repo,
            context=_CONTEXT,
            artifact_store=LocalArtifactStore(store_root),
        )
        (artifact,) = result.artifacts
        self.assertEqual(artifact.schema_version, "dcr_attempts.v1")
        path = store_root / artifact.uri
        with path.open("rb") as data:
            self.assertEqual(file_digest(data, "sha256").hexdigest(), artifact.content_sha256)
        table = pl.read_parquet(path)
        self.assertEqual(table.height, 6 * 3)
        self.assertEqual(set(table["outcome"]), {"estimate"})
        self.assertEqual(set(table["pulse_start_row"]), {50})
        with self.assertRaises(FileExistsError):
            analyze_dcr(
                DCRRequest(selection=DatasetSelection(protocol_family="hppc")),
                repo=self.repo,
                context=_CONTEXT,
                artifact_store=LocalArtifactStore(store_root),
            )


class AnalyzeDCRApplicabilityTests(unittest.TestCase):
    def _repo(self, frames: dict[str, pl.DataFrame], **kwargs: float) -> LocalParquetRepository:
        root = Path(self.enterContext(TemporaryDirectory())) / "catalog"
        return _write_catalog(root, frames, **kwargs)

    def test_truncated_pulse_is_partial_with_per_pulse_diagnostic(self) -> None:
        repo = self._repo({"short": _pulse_frame(pulse_s=8.0)})
        result = analyze_dcr(DCRRequest(), repo=repo, context=_CONTEXT)
        self.assertEqual(result.status, "partial")
        self.assertEqual([s.pulses_analyzed for s in result.summaries], [1, 1, 0])
        (diagnostic,) = result.diagnostics
        self.assertEqual(diagnostic.code, "truncated_pulse")
        self.assertEqual(diagnostic.affected_ids[0], "short-hppc@r1:pulse-1:pulse")
        self.assertTrue(diagnostic.message.startswith("At 10 s: "))

        quiet = analyze_dcr(DCRRequest(include_diagnostics=False), repo=repo, context=_CONTEXT)
        self.assertEqual(quiet.status, "partial")
        self.assertEqual(quiet.diagnostics, ())

    def test_dataset_level_diagnostics_survive_include_diagnostics_false(self) -> None:
        repo = self._repo({"good": _pulse_frame(), "nocycle": _pulse_frame().drop("cycle_count")})
        result = analyze_dcr(
            DCRRequest(group_by=("cycle",), include_diagnostics=False), repo=repo, context=_CONTEXT
        )
        self.assertEqual(result.status, "partial")
        (diagnostic,) = result.diagnostics
        self.assertEqual(diagnostic.code, "filter_unavailable")
        self.assertEqual(diagnostic.affected_ids, ("nocycle-hppc",))
        self.assertEqual(len(result.provenance.input_datasets), 2)

    def test_cycle_groups_sort_numerically_and_null_cycles_are_unavailable(self) -> None:
        pulses = pl.concat(
            [
                _pulse_frame().with_columns(
                    pl.lit(cycle, dtype=pl.Int32).alias("cycle_count"),
                    pl.col("test_time_second") + 100.0 * index,
                )
                for index, cycle in enumerate((2, 10))
            ]
        )
        with_null = _pulse_frame().with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(None)
            .otherwise(pl.col("cycle_count"))
            .alias("cycle_count")
        )
        repo = self._repo({"cycles": pulses, "nullcycle": with_null})
        result = analyze_dcr(
            DCRRequest(group_by=("cycle",), method=DCRSpec(measurement_times_s=(1.0,))),
            repo=repo,
            context=_CONTEXT,
        )
        self.assertEqual([s.group_values[0].value for s in result.summaries], [2, 10])
        self.assertEqual(
            {(d.code, d.affected_ids) for d in result.diagnostics},
            {("filter_unavailable", ("nullcycle-hppc",))},
        )

    def test_missing_temperature_channel_and_missing_cell_metadata(self) -> None:
        repo = self._repo(
            {
                "notemp": _pulse_frame().drop("ambient_temperature_celsius"),
                "orphan": _pulse_frame(),
            }
        )
        result = analyze_dcr(
            DCRRequest(
                selection=DatasetSelection(
                    temperature_range_c=NumericRange(minimum=0.0, maximum=50.0)
                ),
                group_by=("batch",),
            ),
            repo=repo,
            context=_CONTEXT,
        )
        self.assertEqual(result.status, "not_applicable")
        self.assertEqual(
            {(d.code, d.affected_ids) for d in result.diagnostics},
            {("filter_unavailable", ("notemp-hppc",)), ("filter_unavailable", ("orphan-hppc",))},
        )

    def test_suspect_estimates_are_excluded_from_median(self) -> None:
        repo = self._repo(
            {
                "good": _pulse_frame(),
                "flipped": _pulse_frame().with_columns(-pl.col("current_ampere")),
            }
        )
        result = analyze_dcr(DCRRequest(), repo=repo, context=_CONTEXT)
        self.assertEqual(result.status, "partial")
        for summary in result.summaries:
            self.assertEqual((summary.pulses_analyzed, summary.pulses_excluded), (1, 1))
            self.assertGreater(summary.median_resistance_ohm, 0.0)
        self.assertEqual({d.code for d in result.diagnostics}, {"non_positive_resistance"})

    def test_area_specific_resistance_uses_positive_electrode_area(self) -> None:
        repo = self._repo({"cell": _pulse_frame()}, active_area_cm2=50.0)
        result = analyze_dcr(
            DCRRequest(method=DCRSpec(normalize_by_area=True)), repo=repo, context=_CONTEXT
        )
        for summary in result.summaries:
            self.assertAlmostEqual(
                summary.median_area_specific_resistance_ohm_cm2,
                summary.median_resistance_ohm * 50.0,
            )

    def test_unreadable_and_invalid_measurements_are_excluded(self) -> None:
        nan_voltage = _pulse_frame().with_columns(
            pl.when(pl.int_range(pl.len()) == 3)
            .then(float("nan"))
            .otherwise(pl.col("voltage_volt"))
            .alias("voltage_volt")
        )
        root = Path(self.enterContext(TemporaryDirectory())) / "catalog"
        repo = _write_catalog(root, {"nan": nan_voltage, "gone": _pulse_frame()})
        (root / repo.get_dataset("gone-hppc", 1).storage_uri).unlink()
        result = analyze_dcr(DCRRequest(), repo=repo, context=_CONTEXT)
        self.assertEqual(result.status, "not_applicable")
        self.assertEqual(
            {d.code for d in result.diagnostics}, {"invalid_cycling_data", "dataset_unreadable"}
        )
        self.assertEqual(result.provenance.input_datasets, ())


class RegistryAndRuntimeTests(unittest.TestCase):
    def test_registry_resolves_exact_versions_and_checks_types(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory())) / "catalog"
        repo = _write_catalog(root, {"cell": _pulse_frame()})
        registry = build_registry(repo=repo, context_factory=lambda: _CONTEXT)
        self.assertEqual(registry.capabilities(), (DCR_CAPABILITY,))
        tool = registry.get("analyze_dcr", "1.0.0")
        result = tool.call_json({"group_by": ["cell"]})
        self.assertIsInstance(result, DCRResult)
        self.assertEqual(result.status, "success")
        with self.assertRaises(ValidationError):
            tool.call_json({"unexpected": True})
        with self.assertRaises(TypeError):
            tool.call(DCRSpec())
        with self.assertRaises(KeyError):
            registry.get("analyze_dcr", "2.0.0")
        with self.assertRaises(ValueError):
            registry.register(tool)

        def wrong_result(request: object) -> DCRSpec:
            return DCRSpec()

        bad = ToolRegistry()
        bad.register(
            RegisteredTool(
                capability=DCR_CAPABILITY,
                request_type=DCRRequest,
                result_type=DCRResult,
                invoke=wrong_result,
            )
        )
        with self.assertRaises(TypeError):
            bad.get("analyze_dcr", "1.0.0").call(DCRRequest())

    def test_execution_context_is_fresh_and_well_formed(self) -> None:
        first, second = capture_execution_context(), capture_execution_context()
        self.assertNotEqual(first.analysis_id, second.analysis_id)
        self.assertEqual(first.environment_sha256, second.environment_sha256)
        self.assertEqual(first.executed_at.tzinfo, UTC)
        self.assertTrue(first.code_revision)


if __name__ == "__main__":
    unittest.main()
