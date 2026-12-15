"""Tests for DCR tool contracts, repository selection filters, registry, and analyze_dcr handler."""

import unittest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import polars as pl
from pydantic import ValidationError

from battery.data.adapters.parquet import (
    LocalArtifactStore,
    LocalParquetRepository,
    ParquetCatalog,
)
from battery.science.resistance import DCRSpec
from battery.science.segmentation import SegmentationSpec
from battery.tools.capabilities import DCR_TOOL_CAPABILITY
from battery.tools.handlers import analyze_dcr
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.schemas import (
    CycleRange,
    DatasetSelection,
    DCRGroupValue,
    DCRRequest,
    DCRResult,
    NumericRange,
)
from examples.synthetic_cycling import write_synthetic_dataset
from examples.synthetic_database import write_synthetic_database


class ToolContractTests(unittest.TestCase):
    def test_ranges_and_group_value_validation(self) -> None:
        self.assertEqual(NumericRange(minimum=20.0, maximum=30.0).minimum, 20.0)
        with self.assertRaises(ValidationError):
            NumericRange(minimum=30.0, maximum=20.0)

        self.assertEqual(CycleRange(minimum=1, maximum=5).maximum, 5)
        with self.assertRaises(ValidationError):
            CycleRange(minimum=5, maximum=1)
        with self.assertRaises(ValidationError):
            CycleRange(minimum=1.5, maximum=2)  # type: ignore[arg-type]

        self.assertEqual(DCRGroupValue(key="cycle", value=3).value, 3)
        self.assertEqual(DCRGroupValue(key="cell", value="cell-1").value, "cell-1")
        with self.assertRaises(ValidationError):
            DCRGroupValue(key="cycle", value="3")
        with self.assertRaises(ValidationError):
            DCRGroupValue(key="cell", value=1)
        with self.assertRaises(ValidationError):
            DCRGroupValue(key="cycle", value=True)

        with self.assertRaises(ValidationError):
            DCRRequest(group_by=("cell", "cell"))

    def test_registry_registers_retrieves_and_rejects_duplicates(self) -> None:
        registry = ToolRegistry()
        tool = RegisteredTool(
            capability=DCR_TOOL_CAPABILITY,
            request_type=DCRRequest,
            result_type=DCRResult,
            handler=lambda req: req,
        )
        registry.register(tool)
        self.assertEqual(registry.get("analyze_dcr", "1.0"), tool)
        self.assertEqual(registry.list_capabilities(), (DCR_TOOL_CAPABILITY,))

        with self.assertRaises(ValueError):
            registry.register(tool)
        with self.assertRaises(KeyError):
            registry.get("analyze_dcr", "2.0")


class AnalyzeDCRHandlerTests(unittest.TestCase):
    def test_single_synthetic_pulse_end_to_end_with_artifact_and_provenance(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            artifacts_dir = Path(tmp) / "artifacts"
            dataset = write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)
            store = LocalArtifactStore(artifacts_dir)

            request = DCRRequest(
                method=DCRSpec(measurement_times_s=(0.1, 1.0, 10.0)),
                group_by=("cell", "cycle"),
            )
            result = analyze_dcr(request, repo=repo, artifact_store=store)

            self.assertEqual(result.status, "success")
            self.assertEqual(len(result.summaries), 3)
            self.assertEqual(result.diagnostics, ())
            self.assertEqual(result.provenance.tool_name, "analyze_dcr")
            self.assertEqual(result.provenance.tool_version, "1.0")
            self.assertEqual(result.provenance.input_datasets, (dataset,))

            ten_s = result.summaries[2]
            self.assertEqual(ten_s.measurement_time_s, 10.0)
            self.assertEqual(ten_s.cells_analyzed, 1)
            self.assertEqual(ten_s.pulses_analyzed, 1)
            self.assertEqual(ten_s.pulses_excluded, 0)
            self.assertIsNone(ten_s.median_area_specific_resistance_ohm_cm2)
            assert ten_s.median_resistance_ohm is not None
            self.assertAlmostEqual(ten_s.median_resistance_ohm, 0.044787, places=5)
            self.assertEqual(
                ten_s.group_values,
                (
                    DCRGroupValue(key="cell", value="synthetic-cell"),
                    DCRGroupValue(key="cycle", value=1),
                ),
            )

            self.assertEqual(len(result.artifacts), 1)
            artifact = result.artifacts[0]
            self.assertEqual(artifact.schema_version, "dcr_measurements.v1")
            persisted = pl.read_parquet(artifacts_dir / artifact.uri)
            self.assertEqual(persisted.height, 3)
            self.assertIn("resistance_ohm", persisted.columns)

            # Changing method settings updates resolved_config_sha256
            alt_result = analyze_dcr(
                DCRRequest(method=DCRSpec(measurement_times_s=(5.0,))),
                repo=repo,
            )
            self.assertNotEqual(
                result.provenance.resolved_config_sha256,
                alt_result.provenance.resolved_config_sha256,
            )

    def test_multi_cell_benchmark_grouping_and_repository_filters(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=2, aging_cycles=2)
            repo = LocalParquetRepository(root)

            # Verify new repository filters
            design1_cells = repo.list_cells(design_id="suite-design-1")
            self.assertEqual(len(design1_cells), 2)
            design1_hppc = repo.list_datasets(
                design_id="suite-design-1",
                protocol_family="hppc",
                origin="simulated",
            )
            self.assertEqual(len(design1_hppc), 2)

            request = DCRRequest(
                selection=DatasetSelection(protocol_family="hppc", origin="simulated"),
                method=DCRSpec(measurement_times_s=(0.1, 1.0, 10.0)),
                group_by=("design",),
            )
            result = analyze_dcr(request, repo=repo)
            self.assertEqual(result.status, "success")
            self.assertEqual(len(result.summaries), 9)  # 3 designs * 3 times

            expected_df = pl.read_csv(root / "expected.csv")
            for summary in result.summaries:
                design_id = summary.group_values[0].value
                assert isinstance(design_id, str)
                cell_ids = {c.cell_id for c in repo.list_cells(design_id=design_id)}
                dataset_ids = {
                    d.dataset_id
                    for d in repo.list_datasets(design_id=design_id, protocol_family="hppc")
                }
                ref_values = (
                    expected_df.filter(
                        pl.col("dataset_id").is_in(list(dataset_ids))
                        & (pl.col("metric") == "dcr")
                        & (pl.col("measurement_time_s") == summary.measurement_time_s)
                    )
                    .get_column("value")
                    .to_list()
                )
                self.assertEqual(summary.cells_analyzed, len(cell_ids))
                self.assertEqual(summary.pulses_analyzed, len(cell_ids))
                self.assertEqual(summary.pulses_excluded, 0)
                assert summary.median_resistance_ohm is not None
                self.assertAlmostEqual(summary.median_resistance_ohm, median(ref_values), places=5)

    def test_suspect_estimates_are_excluded_from_median(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory())) / "db"
        write_synthetic_database(root, cells_per_design=1, aging_cycles=1)
        repo = LocalParquetRepository(root)
        good, flipped, *_ = repo.list_datasets(protocol_family="hppc")
        assert good.source.cell_id is not None and flipped.source.cell_id is not None
        artifact = root / flipped.storage.uri
        pl.read_parquet(artifact).with_columns(-pl.col("current_ampere")).write_parquet(artifact)
        store = LocalArtifactStore(root / "artifacts")
        method = DCRSpec(measurement_times_s=(10.0,))

        def run(*cell_ids: str) -> DCRResult:
            return analyze_dcr(
                DCRRequest(
                    method=method,
                    selection=DatasetSelection(cell_ids=cell_ids, protocol_family="hppc"),
                ),
                repo=repo,
                artifact_store=store,
            )

        reference = run(good.source.cell_id)
        mixed = run(good.source.cell_id, flipped.source.cell_id)
        self.assertEqual(mixed.status, "partial")
        (summary,) = mixed.summaries
        self.assertEqual(summary.pulses_analyzed, 1)
        self.assertEqual(summary.pulses_excluded, 1)
        self.assertEqual(summary.cells_analyzed, 1)
        self.assertEqual(
            summary.median_resistance_ohm, reference.summaries[0].median_resistance_ohm
        )
        self.assertEqual(
            {diagnostic.code for diagnostic in mixed.diagnostics}, {"non_positive_resistance"}
        )

        all_suspect = run(flipped.source.cell_id)
        self.assertEqual(all_suspect.status, "not_applicable")
        (summary,) = all_suspect.summaries
        self.assertEqual(summary.pulses_analyzed, 0)
        self.assertEqual(summary.pulses_excluded, 1)
        self.assertEqual(summary.cells_analyzed, 0)
        self.assertIsNone(summary.median_resistance_ohm)
        (artifact_ref,) = all_suspect.artifacts
        self.assertEqual(artifact_ref.schema_version, "dcr_measurements.v1")
        stored = pl.read_parquet(root / "artifacts" / artifact_ref.uri)
        self.assertEqual(stored["quality"].to_list(), ["suspect"])
        self.assertLess(stored.item(0, "resistance_ohm"), 0.0)

        quiet = analyze_dcr(
            DCRRequest(
                method=method,
                selection=DatasetSelection(
                    cell_ids=(flipped.source.cell_id,), protocol_family="hppc"
                ),
                include_diagnostics=False,
            ),
            repo=repo,
        )
        self.assertEqual(quiet.status, "not_applicable")
        self.assertEqual([diag.code for diag in quiet.diagnostics], ["no_valid_estimates"])

    def test_unreadable_and_invalid_measurements_are_excluded(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory())) / "db"
        write_synthetic_database(root, cells_per_design=2, aging_cycles=1)
        repo = LocalParquetRepository(root)
        missing, corrupt, nan, wrong_units, truncated, good = repo.list_datasets(
            protocol_family="hppc"
        )
        (root / missing.storage.uri).unlink()
        (root / corrupt.storage.uri).write_bytes(b"not parquet")
        nan_path = root / nan.storage.uri
        pl.read_parquet(nan_path).with_columns(
            pl.when(pl.int_range(pl.len()) == 3)
            .then(float("nan"))
            .otherwise(pl.col("voltage_volt"))
            .alias("voltage_volt")
        ).write_parquet(nan_path)
        unit_path = root / wrong_units.storage.uri
        pl.read_parquet(unit_path).rename({"current_ampere": "current_milliampere"}).write_parquet(
            unit_path
        )
        short_path = root / truncated.storage.uri
        pl.read_parquet(short_path).slice(1).write_parquet(short_path)

        request = DCRRequest(
            selection=DatasetSelection(protocol_family="hppc"), include_diagnostics=False
        )
        mixed = analyze_dcr(request, repo=repo)
        self.assertEqual(mixed.status, "partial")
        self.assertEqual(len(mixed.summaries), 3)
        for summary in mixed.summaries:
            self.assertEqual(summary.pulses_analyzed, 1)
            self.assertEqual(summary.pulses_excluded, 0)
            assert summary.median_resistance_ohm is not None
            self.assertGreater(summary.median_resistance_ohm, 0.0)

        expected_diagnostics = {
            ("dataset_unreadable", (missing.dataset_id,)),
            ("dataset_unreadable", (corrupt.dataset_id,)),
            ("invalid_cycling_data", (nan.dataset_id,)),
            ("invalid_cycling_data", (wrong_units.dataset_id,)),
            ("invalid_cycling_data", (truncated.dataset_id,)),
        }
        self.assertEqual(
            {(diag.code, diag.affected_ids) for diag in mixed.diagnostics}, expected_diagnostics
        )
        self.assertEqual(
            mixed.provenance.input_datasets, (missing, corrupt, nan, wrong_units, truncated, good)
        )

        bad_cell_ids = (missing, corrupt, nan, wrong_units, truncated)
        failed = analyze_dcr(
            request.model_copy(
                update={
                    "selection": DatasetSelection(
                        protocol_family="hppc",
                        cell_ids=tuple(
                            dataset.source.cell_id
                            for dataset in bad_cell_ids
                            if dataset.source.cell_id is not None
                        ),
                    )
                }
            ),
            repo=repo,
        )
        self.assertEqual(failed.status, "not_applicable")
        self.assertEqual(failed.summaries, ())
        self.assertEqual(failed.artifacts, ())
        self.assertEqual(
            {(diag.code, diag.affected_ids) for diag in failed.diagnostics}, expected_diagnostics
        )

    def test_truncated_pulse_partial_status_and_mixed_modality_warning(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=1, aging_cycles=2)
            repo = LocalParquetRepository(root)

            # Selecting all protocols for one cell includes EIS (unsupported_modality)
            # and requesting 20 s exceeds the 15 s HPPC pulse (truncated_pulse)
            request = DCRRequest(
                selection=DatasetSelection(cell_ids=("suite-cell-1-01",)),
                method=DCRSpec(measurement_times_s=(1.0, 20.0)),
                group_by=("cell",),
            )
            result = analyze_dcr(request, repo=repo)
            self.assertEqual(result.status, "partial")
            codes = {d.code for d in result.diagnostics}
            self.assertIn("unsupported_modality", codes)
            self.assertIn("truncated_pulse", codes)

            by_time = {s.measurement_time_s: s for s in result.summaries}
            self.assertGreater(by_time[1.0].pulses_analyzed, 0)
            self.assertGreater(by_time[20.0].pulses_excluded, 0)

    def test_empty_selection_returns_not_applicable_without_writing_artifacts(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            artifacts_dir = Path(tmp) / "artifacts"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)
            store = LocalArtifactStore(artifacts_dir)

            request = DCRRequest(
                selection=DatasetSelection(origin="experimental"),
                include_diagnostics=False,
            )
            result = analyze_dcr(request, repo=repo, artifact_store=store)
            self.assertEqual(result.status, "not_applicable")
            self.assertEqual(result.summaries, ())
            self.assertEqual(result.artifacts, ())
            self.assertEqual(list(artifacts_dir.iterdir()), [])
            # Essential error diagnostic remains visible even when include_diagnostics=False
            self.assertEqual([d.code for d in result.diagnostics], ["no_matching_datasets"])

    def test_registry_invocation_round_trip(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)

            registry = ToolRegistry()
            registry.register(
                RegisteredTool(
                    capability=DCR_TOOL_CAPABILITY,
                    request_type=DCRRequest,
                    result_type=DCRResult,
                    handler=lambda req: analyze_dcr(req, repo=repo),
                )
            )
            registered = registry.get("analyze_dcr", "1.0")
            result = registered.handler(DCRRequest())
            self.assertIsInstance(result, DCRResult)
            self.assertEqual(result.status, "success")

    def test_cycle_temperature_no_pulse_and_area_normalization_branches(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            artifacts_dir = Path(tmp) / "artifacts"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)
            store = LocalArtifactStore(artifacts_dir)

            # Out-of-range cycle_range excludes the cycle-1 pulse
            out_cycle = analyze_dcr(
                DCRRequest(
                    selection=DatasetSelection(cycle_range=CycleRange(minimum=2, maximum=5))
                ),
                repo=repo,
            )
            self.assertEqual(out_cycle.status, "not_applicable")

            # Out-of-range temperature_range_c excludes the 25 C pulse; in-range succeeds
            out_temp = analyze_dcr(
                DCRRequest(
                    selection=DatasetSelection(
                        temperature_range_c=NumericRange(minimum=30.0, maximum=40.0)
                    )
                ),
                repo=repo,
            )
            self.assertEqual(out_temp.status, "not_applicable")
            in_temp = analyze_dcr(
                DCRRequest(
                    selection=DatasetSelection(
                        temperature_range_c=NumericRange(minimum=20.0, maximum=30.0)
                    )
                ),
                repo=repo,
            )
            self.assertEqual(in_temp.status, "success")

            # Segmentation minimum_duration_s above 15 s emits no_pulses_detected
            no_pulse = analyze_dcr(
                DCRRequest(segmentation=SegmentationSpec(minimum_duration_s=30.0)),
                repo=repo,
            )
            self.assertEqual(no_pulse.status, "not_applicable")
            self.assertIn("no_pulses_detected", {d.code for d in no_pulse.diagnostics})

            # normalize_by_area without active_area_cm2 reports missing_active_area
            missing_area = analyze_dcr(
                DCRRequest(method=DCRSpec(measurement_times_s=(10.0,), normalize_by_area=True)),
                repo=repo,
            )
            self.assertEqual(missing_area.status, "not_applicable")
            self.assertIn("missing_active_area", {d.code for d in missing_area.diagnostics})

            # Adding positive_electrode.active_area_cm2 enables ASR in persisted artifact
            catalog_path = root / "catalog.json"
            catalog = ParquetCatalog.model_validate_json(catalog_path.read_bytes())
            design = catalog.designs[0]
            updated_design = design.model_copy(
                update={
                    "positive_electrode": design.positive_electrode.model_copy(
                        update={"active_area_cm2": 20.0}
                    )
                }
            )
            catalog_path.write_text(
                catalog.model_copy(update={"designs": (updated_design,)}).model_dump_json(),
                encoding="utf-8",
            )
            repo_with_area = LocalParquetRepository(root)
            with_area = analyze_dcr(
                DCRRequest(method=DCRSpec(measurement_times_s=(10.0,), normalize_by_area=True)),
                repo=repo_with_area,
                artifact_store=store,
            )
            self.assertEqual(with_area.status, "success")
            summary = with_area.summaries[0]
            assert summary.median_resistance_ohm is not None
            assert summary.median_area_specific_resistance_ohm_cm2 is not None
            self.assertAlmostEqual(
                summary.median_area_specific_resistance_ohm_cm2,
                summary.median_resistance_ohm * 20.0,
                places=9,
            )
            persisted = pl.read_parquet(artifacts_dir / with_area.artifacts[0].uri)
            asr = persisted["area_specific_resistance_ohm_cm2"][0]
            self.assertAlmostEqual(asr, 0.044787 * 20.0, places=4)

    def test_dcr_summary_excludes_suspect_estimates_and_reports_asr(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=2, aging_cycles=1)
            catalog_path = root / "catalog.json"
            catalog = ParquetCatalog.model_validate_json(catalog_path.read_bytes())
            updated_designs = tuple(
                design.model_copy(
                    update={
                        "positive_electrode": design.positive_electrode.model_copy(
                            update={"active_area_cm2": 15.0 + index}
                        )
                    }
                )
                for index, design in enumerate(catalog.designs)
            )
            catalog_path.write_text(
                catalog.model_copy(update={"designs": updated_designs}).model_dump_json(),
                encoding="utf-8",
            )
            repo = LocalParquetRepository(root)

            no_asr = analyze_dcr(
                DCRRequest(
                    selection=DatasetSelection(protocol_family="hppc"),
                    method=DCRSpec(measurement_times_s=(10.0,), normalize_by_area=False),
                    group_by=("design",),
                ),
                repo=repo,
            )
            self.assertEqual(no_asr.status, "success")
            self.assertTrue(
                all(s.median_area_specific_resistance_ohm_cm2 is None for s in no_asr.summaries)
            )

            with_asr = analyze_dcr(
                DCRRequest(
                    selection=DatasetSelection(protocol_family="hppc"),
                    method=DCRSpec(measurement_times_s=(10.0,), normalize_by_area=True),
                    group_by=("design",),
                ),
                repo=repo,
            )
            self.assertEqual(with_asr.status, "success")
            area_by_design = {
                d.design_id: d.positive_electrode.active_area_cm2 for d in updated_designs
            }
            for summary in with_asr.summaries:
                design_id = summary.group_values[0].value
                assert isinstance(design_id, str)
                area = area_by_design[design_id]
                assert area is not None
                assert summary.median_resistance_ohm is not None
                assert summary.median_area_specific_resistance_ohm_cm2 is not None
                self.assertAlmostEqual(
                    summary.median_area_specific_resistance_ohm_cm2,
                    summary.median_resistance_ohm * area,
                    places=9,
                )

            # Inject a 6 mV drifting baseline on one cell's Parquet trace -> suspect excluded
            target_dataset = repo.list_datasets(cell_id="suite-cell-1-01", protocol_family="hppc")[
                0
            ]
            parquet_path = root / target_dataset.storage.uri
            frame = pl.read_parquet(parquet_path)
            times = frame.get_column("test_time_second").to_list()
            voltages = frame.get_column("voltage_volt").to_list()
            window_indices = [idx for idx, t in enumerate(times) if 4.0 - 1e-9 <= t < 5.0 - 1e-9]
            for pos, idx in enumerate(window_indices):
                voltages[idx] += -0.006 * (1.0 - pos / (len(window_indices) - 1))
            frame.with_columns(pl.Series("voltage_volt", voltages)).write_parquet(
                parquet_path, compression="zstd"
            )

            artifacts_dir = Path(tmp) / "artifacts"
            store = LocalArtifactStore(artifacts_dir)
            with_suspect = analyze_dcr(
                DCRRequest(
                    selection=DatasetSelection(
                        design_ids=("suite-design-1",), protocol_family="hppc"
                    ),
                    method=DCRSpec(measurement_times_s=(10.0,), normalize_by_area=True),
                    group_by=("design",),
                ),
                repo=repo,
                artifact_store=store,
            )
            self.assertEqual(with_suspect.status, "partial")
            self.assertEqual(len(with_suspect.summaries), 1)
            design1_summary = with_suspect.summaries[0]
            self.assertEqual(design1_summary.cells_analyzed, 1)
            self.assertEqual(design1_summary.pulses_analyzed, 1)
            self.assertEqual(design1_summary.pulses_excluded, 1)
            self.assertIn("unstable_baseline", {d.code for d in with_suspect.diagnostics})

            # Median comes strictly from the remaining valid cell (suite-cell-1-02)
            valid_only = analyze_dcr(
                DCRRequest(
                    selection=DatasetSelection(
                        cell_ids=("suite-cell-1-02",), protocol_family="hppc"
                    ),
                    method=DCRSpec(measurement_times_s=(10.0,), normalize_by_area=True),
                ),
                repo=repo,
            )
            assert design1_summary.median_resistance_ohm is not None
            assert valid_only.summaries[0].median_resistance_ohm is not None
            self.assertAlmostEqual(
                design1_summary.median_resistance_ohm,
                valid_only.summaries[0].median_resistance_ohm,
                places=12,
            )
            assert design1_summary.median_area_specific_resistance_ohm_cm2 is not None
            assert valid_only.summaries[0].median_area_specific_resistance_ohm_cm2 is not None
            self.assertAlmostEqual(
                design1_summary.median_area_specific_resistance_ohm_cm2,
                valid_only.summaries[0].median_area_specific_resistance_ohm_cm2,
                places=12,
            )
            # Suspect estimate is still preserved in the persisted measurements artifact
            persisted = pl.read_parquet(artifacts_dir / with_suspect.artifacts[0].uri)
            self.assertEqual(persisted.height, 2)
            self.assertEqual(sorted(persisted["quality"].to_list()), ["suspect", "valid"])

    def test_local_artifact_store_rejects_path_traversal(self) -> None:
        with TemporaryDirectory() as tmp:
            store = LocalArtifactStore(Path(tmp) / "artifacts")
            for bad_id in ("../escape", "sub/dir", "..", "."):
                with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                    store.write_bytes(
                        artifact_id=bad_id,
                        media_type="application/json",
                        data=b"{}",
                    )


if __name__ == "__main__":
    unittest.main()
