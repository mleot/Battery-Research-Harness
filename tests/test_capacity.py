"""Verify per-cycle charge, energy, and efficiency integration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from pydantic import ValidationError

from battery.data.adapters.parquet import LocalParquetRepository
from battery.science.capacity import CapacitySpec, calculate_cycle_metrics
from examples.synthetic_database import write_synthetic_database


def _frame(
    times: list[float], currents: list[float], cycles: list[int], voltage_v: float = 4.0
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "test_time_second": times,
            "voltage_volt": [voltage_v] * len(times),
            "current_ampere": currents,
            "cycle_count": pl.Series(cycles, dtype=pl.Int32),
        }
    )


class CapacityTests(unittest.TestCase):
    def test_synthetic_suite_discharge_capacity_matches_reference(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory())) / "suite"
        write_synthetic_database(root, cells_per_design=1, aging_cycles=4)
        repo = LocalParquetRepository(root)
        truth = pl.read_csv(root / "expected.csv").filter(pl.col("metric") == "discharge_capacity")
        compared = 0
        for family in ("rate_capability", "aging"):
            for dataset in repo.list_datasets(protocol_family=family):
                metrics = {
                    m.cycle_index: m
                    for m in calculate_cycle_metrics(
                        repo.scan(dataset).collect(), spec=CapacitySpec()
                    )
                }
                for row in truth.filter(pl.col("dataset_id") == dataset.dataset_id).iter_rows(
                    named=True
                ):
                    metric = metrics[row["cycle_index"]]
                    self.assertAlmostEqual(metric.discharge_capacity_ah, row["value"], delta=1e-9)
                    self.assertAlmostEqual(metric.coulombic_efficiency, 1.0, delta=1e-9)
                    compared += 1
        self.assertEqual(compared, 3 * (3 + 4))

    def test_zero_order_hold_and_trapezoid_on_unlogged_step_boundary(self) -> None:
        # 1 A charge logged at 0 and 30 s, then rest logged from 45 s: the true step ends at 45 s.
        samples = _frame([0.0, 30.0, 45.0, 60.0], [1.0, 1.0, 0.0, 0.0], [1, 1, 1, 1])
        (zoh,) = calculate_cycle_metrics(samples, spec=CapacitySpec())
        (trap,) = calculate_cycle_metrics(samples, spec=CapacitySpec(integration_rule="trapezoid"))
        self.assertAlmostEqual(zoh.charge_capacity_ah, 45.0 / 3600)
        self.assertAlmostEqual(trap.charge_capacity_ah, 37.5 / 3600)
        self.assertAlmostEqual(zoh.charge_energy_wh, 4.0 * 45.0 / 3600)
        self.assertEqual(zoh.discharge_capacity_ah, 0.0)
        self.assertAlmostEqual(zoh.coulombic_efficiency, 0.0)

    def test_cycle_boundary_interval_belongs_to_earlier_cycle(self) -> None:
        samples = _frame(
            [0.0, 10.0, 20.0, 30.0, 40.0], [2.0, -1.0, -1.0, 0.5, 0.5], [1, 1, 1, 2, 2]
        )
        first, second = calculate_cycle_metrics(samples, spec=CapacitySpec())
        self.assertAlmostEqual(first.charge_capacity_ah, 20.0 / 3600)
        self.assertAlmostEqual(first.discharge_capacity_ah, 20.0 / 3600)
        self.assertAlmostEqual(first.coulombic_efficiency, 1.0)
        self.assertAlmostEqual(second.charge_capacity_ah, 5.0 / 3600)
        self.assertEqual((second.rows.start_row, second.rows.stop_row_exclusive), (3, 5))

    def test_structured_diagnostics(self) -> None:
        gap = _frame([0.0, 30.0, 200.0], [1.0, 1.0, 1.0], [1, 1, 1])
        (metric,) = calculate_cycle_metrics(gap, spec=CapacitySpec())
        self.assertIsNone(metric.charge_capacity_ah)
        self.assertEqual(metric.diagnostics[0].code, "excessive_sampling_gap")

        no_charge = _frame([0.0, 10.0], [-1.0, -1.0], [1, 1])
        (metric,) = calculate_cycle_metrics(no_charge, spec=CapacitySpec())
        self.assertIsNone(metric.coulombic_efficiency)
        self.assertEqual(metric.diagnostics[0].code, "no_charge_throughput")

        (metric,) = calculate_cycle_metrics(no_charge.drop("cycle_count"), spec=CapacitySpec())
        self.assertEqual(metric.diagnostics[0].code, "missing_cycle_index")
        self.assertIsNone(metric.discharge_capacity_ah)

    def test_invalid_inputs(self) -> None:
        self.assertEqual(calculate_cycle_metrics(_frame([], [], []), spec=CapacitySpec()), ())
        with self.assertRaisesRegex(ValueError, "voltage_volt"):
            calculate_cycle_metrics(
                _frame([0.0], [0.0], [1]).drop("voltage_volt"), spec=CapacitySpec()
            )
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            calculate_cycle_metrics(_frame([1.0, 0.0], [0.0, 0.0], [1, 1]), spec=CapacitySpec())
        with self.assertRaises(ValidationError):
            CapacitySpec(maximum_gap_s=0.0)


if __name__ == "__main__":
    unittest.main()
