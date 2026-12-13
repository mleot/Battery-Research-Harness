"""Capacity regression tests for thresholds, sampling, cycle boundaries, and lenses."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.domain.dataset import DatasetRef, DatasetSource, DatasetStorage
from battery.domain.protocol import Protocol
from battery.science.capacity import CapacitySpec, calculate_cycle_capacity
from battery.tools.handlers import analyze_cycle_capacity
from battery.tools.mcp_server import call_mcp_tool
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import CapacityRequest, CapacityResult, DatasetSelection
from examples.synthetic_database import write_synthetic_database


def _samples(
    times: list[float], currents: list[float], steps: list[int] | None = None
) -> pl.DataFrame:
    samples = pl.DataFrame({"test_time_second": times, "current_ampere": currents})
    return (
        samples.with_columns(step_count=pl.Series(steps, dtype=pl.Int32))
        if steps is not None
        else samples
    )


class CapacityKernelTests(unittest.TestCase):
    def test_step_transitions_and_duplicate_times_preserve_rectangular_areas(self) -> None:
        samples = _samples(
            [0.0, 3600.0, 3600.0, 5400.0],
            [2.0, 0.0, -3.0, 0.0],
            [1, 2, 3, 4],
        )
        result = calculate_cycle_capacity(
            samples, spec=CapacitySpec(maximum_gap_s=3600), nominal_capacity_ah=2.0
        )
        self.assertEqual(result.diagnostics, ())
        self.assertEqual(result.charge_capacity_ah, 2.0)
        self.assertEqual(result.discharge_capacity_ah, 1.5)
        self.assertEqual(result.mean_discharge_current_a, 3.0)
        self.assertEqual(result.discharge_c_rate, 1.5)

    def test_linear_zero_crossing_integrates_both_triangles(self) -> None:
        result = calculate_cycle_capacity(_samples([0.0, 30.0], [1.0, -2.0]), spec=CapacitySpec())
        self.assertEqual(result.charge_capacity_ah, 5 / 3600)
        self.assertEqual(result.discharge_capacity_ah, 20 / 3600)
        self.assertEqual(result.mean_discharge_current_a, 1.0)

    def test_large_gap_rejects_entire_cycle(self) -> None:
        result = calculate_cycle_capacity(
            _samples([0.0, 61.0, 62.0], [1.0, -1.0, 0.0]), spec=CapacitySpec()
        )
        self.assertEqual([item.code for item in result.diagnostics], ["capacity_sampling_gap"])
        self.assertIsNone(result.charge_capacity_ah)
        self.assertIsNone(result.discharge_capacity_ah)

    def test_gap_limit_tolerates_timestamp_rounding(self) -> None:
        result = calculate_cycle_capacity(
            _samples([100000.1, 100000.2, 100000.3], [1.0, -1.0, 0.0]),
            spec=CapacitySpec(maximum_gap_s=0.1),
        )
        self.assertEqual(result.diagnostics, ())

    def test_rest_noise_cannot_supply_missing_phase(self) -> None:
        result = calculate_cycle_capacity(
            _samples([0.0, 30.0, 60.0], [0.00001, -1.0, -0.00001]), spec=CapacitySpec()
        )
        self.assertEqual([item.code for item in result.diagnostics], ["missing_charge"])
        self.assertIsNone(result.charge_capacity_ah)
        self.assertIsNotNone(result.discharge_capacity_ah)

    def test_active_edge_censors_only_the_affected_phase(self) -> None:
        samples = _samples([10.0, 20.0, 30.0], [1.0, -1.0, -1.0])
        for edge in ({"at_trace_end": True}, {"next_current_a": -2.0}):
            with self.subTest(edge=edge):
                result = calculate_cycle_capacity(samples, spec=CapacitySpec(), **edge)
                self.assertEqual(
                    [item.code for item in result.diagnostics], ["truncated_discharge"]
                )
                self.assertIsNotNone(result.charge_capacity_ah)
                self.assertIsNone(result.discharge_capacity_ah)
        result = calculate_cycle_capacity(samples, spec=CapacitySpec(), at_trace_start=True)
        self.assertEqual([item.code for item in result.diagnostics], ["truncated_charge"])
        self.assertIsNone(result.charge_capacity_ah)
        self.assertIsNotNone(result.discharge_capacity_ah)


class CapacityLensTests(unittest.TestCase):
    def test_discharge_without_recharge_is_usable_only_for_rate(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        samples = _samples([0.0, 10.0, 20.0], [0.0, -1.0, 0.0], [1, 2, 3]).with_columns(
            voltage_volt=pl.lit(3.5), cycle_count=pl.lit(1, dtype=pl.Int32)
        )
        artifact = root / "cycling.parquet"
        samples.write_parquet(artifact)
        storage = DatasetStorage(
            uri=artifact.name,
            content_sha256=sha256(artifact.read_bytes()).hexdigest(),
            row_count=samples.height,
            schema_version="cycling.v1",
        )
        protocols = (
            Protocol(
                protocol_id="aging", revision=1, family="aging", name="Aging", procedure_ref="test"
            ),
            Protocol(
                protocol_id="rate",
                revision=1,
                family="rate_capability",
                name="Rate",
                procedure_ref="test",
            ),
        )
        datasets = tuple(
            DatasetRef(
                dataset_id=protocol.protocol_id,
                revision=1,
                modality="cycling",
                origin="simulated",
                storage=storage,
                source=DatasetSource(protocol_id=protocol.protocol_id, protocol_revision=1),
            )
            for protocol in protocols
        )
        catalog = ParquetCatalog(protocols=protocols, datasets=datasets)
        (root / "catalog.json").write_text(catalog.model_dump_json(), encoding="utf-8")
        repo = LocalParquetRepository(root)
        aging = analyze_cycle_capacity(CapacityRequest(lens="aging"), repo=repo)
        rate = analyze_cycle_capacity(CapacityRequest(lens="rate_capability"), repo=repo)
        self.assertEqual(aging.status, "not_applicable")
        self.assertEqual(rate.status, "success")
        self.assertFalse(aging.cycles[0].usable)
        self.assertTrue(rate.cycles[0].usable)
        self.assertEqual(aging.cycles[0].metrics, rate.cycles[0].metrics)
        self.assertEqual(rate.cycles[0].metrics.mean_discharge_current_a, 1.0)
        self.assertIsNone(rate.cycles[0].metrics.discharge_c_rate)

    def test_synthetic_rate_and_aging_reproduce_both_reference_series(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory())) / "suite"
        write_synthetic_database(root, cells_per_design=1, aging_cycles=3)
        repo = LocalParquetRepository(root)
        selection = DatasetSelection(cell_ids=("suite-cell-1-01",))
        expected = pl.read_csv(root / "expected.csv")
        for lens in ("aging", "rate_capability"):
            with self.subTest(lens=lens):
                result = analyze_cycle_capacity(
                    CapacityRequest(lens=lens, selection=selection), repo=repo, code_revision="test"
                )
                self.assertEqual(result.lens, lens)
                self.assertEqual(result.status, "success")
                self.assertEqual(result.provenance.code_revision, "test")
                self.assertEqual(
                    result.provenance.resolved_config["selection"]["protocol_family"], lens
                )
                (dataset,) = result.provenance.input_datasets
                reference = expected.filter(pl.col("dataset_id") == dataset.dataset_id)
                self.assertEqual([cycle.segment.cycle_index for cycle in result.cycles], [1, 2, 3])
                self.assertEqual(
                    [cycle.metrics.discharge_c_rate for cycle in result.cycles],
                    [None, None, None] if lens == "aging" else [0.5, 1.0, 2.0],
                )
                for cycle, capacity in zip(result.cycles, reference["value"], strict=True):
                    self.assertTrue(cycle.usable)
                    self.assertEqual(cycle.segment.dataset, dataset)
                    self.assertAlmostEqual(cycle.metrics.discharge_capacity_ah, capacity)
                    self.assertAlmostEqual(cycle.metrics.charge_capacity_ah, capacity)

        registry = build_default_registry(repo=repo)
        raw = call_mcp_tool(
            registry,
            "analyze_cycle_capacity",
            {
                "lens": "aging",
                "selection": {
                    "cell_ids": ["suite-cell-1-01"],
                    "cycle_range": {"minimum": 2, "maximum": 2},
                },
            },
        )
        self.assertEqual(CapacityResult.model_validate(raw).cycles[0].segment.cycle_index, 2)
