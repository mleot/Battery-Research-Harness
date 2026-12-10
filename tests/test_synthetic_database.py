"""Check that the synthetic suite supports multi-protocol analysis."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository
from battery.data.validation import CURRENT_COLUMN, TIME_COLUMN, VOLTAGE_COLUMN
from examples.synthetic_database import write_synthetic_database


class SyntheticDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = Path(self.enterContext(TemporaryDirectory()))
        self.root = temporary / "database"
        self.catalog = write_synthetic_database(self.root, cells_per_design=1, aging_cycles=4)
        self.repository = LocalParquetRepository(self.root)
        self.truth = pl.read_csv(self.root / "expected.csv")

    def test_catalog_supports_combined_cell_and_protocol_queries(self) -> None:
        self.assertEqual(len(self.catalog.cells), 3)
        self.assertEqual(len(self.catalog.designs), 3)
        self.assertEqual(len(self.repository.list_datasets()), 12)
        for cell in self.catalog.cells:
            datasets = self.repository.list_datasets(cell_id=cell.cell_id)
            self.assertEqual(len(datasets), 4)
            self.assertEqual({dataset.origin for dataset in datasets}, {"simulated"})
            for dataset in datasets:
                self.repository.verify_dataset(dataset)
        self.assertEqual(self.repository.list_datasets(cell_id="unknown"), ())
        self.assertEqual(self.repository.list_datasets(protocol_family="gitt"), ())

    def test_dcr_reference_matches_the_recorded_pulse(self) -> None:
        (dataset,) = self.repository.list_datasets(
            cell_id="suite-cell-1-01", protocol_family="hppc"
        )
        trace = self.repository.scan(dataset).collect()
        current = trace.filter(pl.col(TIME_COLUMN) == 5.0).item(0, CURRENT_COLUMN)
        baseline = trace.filter(pl.col(TIME_COLUMN) < 5.0)[VOLTAGE_COLUMN].mean()
        expected_rows = self.truth.filter(pl.col("dataset_id") == dataset.dataset_id)
        for row in expected_rows.iter_rows(named=True):
            with self.subTest(seconds=row["measurement_time_s"]):
                elapsed = 5.0 + row["measurement_time_s"]
                voltage = trace.filter((pl.col(TIME_COLUMN) - elapsed).abs() < 1e-9).item(
                    0, VOLTAGE_COLUMN
                )
                self.assertAlmostEqual((voltage - baseline) / current, row["value"], places=12)

    def test_rate_and_aging_capacities_match_current_integrals(self) -> None:
        for family in ("rate_capability", "aging"):
            with self.subTest(family=family):
                (dataset,) = self.repository.list_datasets(
                    cell_id="suite-cell-1-01", protocol_family=family
                )
                data = self.repository.scan(dataset)
                delta_s = pl.col(TIME_COLUMN).shift(-1) - pl.col(TIME_COLUMN)
                per_cycle = (
                    data.with_columns(
                        ((-pl.col(CURRENT_COLUMN)).clip(lower_bound=0) * delta_s / 3600)
                        .fill_null(0)
                        .alias("discharged_ah")
                    )
                    .group_by("cycle_count")
                    .agg(pl.col("discharged_ah").sum())
                    .sort("cycle_count")
                    .collect()
                )
                expected = self.truth.filter(pl.col("dataset_id") == dataset.dataset_id).sort(
                    "cycle_index"
                )
                self.assertEqual(per_cycle.height, 3 if family == "rate_capability" else 4)
                for actual, reference in zip(
                    per_cycle["discharged_ah"], expected["value"], strict=True
                ):
                    self.assertAlmostEqual(actual, reference, places=11)
                self.assertGreater(per_cycle["discharged_ah"][0], per_cycle["discharged_ah"][-1])

    def test_impedance_magnitude_and_sign_at_characteristic_frequency(self) -> None:
        (dataset,) = self.repository.list_datasets(cell_id="suite-cell-1-01", protocol_family="eis")
        self.assertEqual(dataset.modality, "impedance")
        spectrum = self.repository.scan(dataset).collect()
        expected = self.truth.filter(pl.col("dataset_id") == dataset.dataset_id)
        values = dict(zip(expected["metric"], expected["value"], strict=True))
        corner = spectrum.filter(
            (pl.col("frequency_hertz") - values["corner_frequency"]).abs() < 1e-12
        )
        self.assertEqual(spectrum.height, 62)
        self.assertTrue(spectrum["frequency_hertz"].is_sorted())
        self.assertAlmostEqual(
            corner.item(0, "real_impedance_ohm"),
            values["series_resistance"] + values["polarization_resistance"] / 2,
        )
        self.assertAlmostEqual(
            corner.item(0, "imaginary_impedance_ohm"), -values["polarization_resistance"] / 2
        )
