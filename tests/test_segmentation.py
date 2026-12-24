"""Tests for shared pulse, step, and cycle segmentation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from pydantic import ValidationError

from battery.data.adapters.parquet import LocalParquetRepository
from battery.domain.dataset import DatasetRef, DatasetStorage
from battery.science.resistance import DCREstimate, DCRSpec, calculate_dcr
from battery.science.segmentation import (
    SegmentationSpec,
    detect_cycles,
    detect_pulses,
    detect_steps,
)
from examples.synthetic_cycling import PULSE_START, PULSE_STOP, write_synthetic_dataset
from examples.synthetic_database import write_synthetic_database


def _make_dataset(row_count: int, dataset_id: str = "seg-test") -> DatasetRef:
    return DatasetRef(
        dataset_id=dataset_id,
        revision=1,
        modality="cycling",
        origin="simulated",
        storage=DatasetStorage(
            uri="cycling.parquet",
            content_sha256="a" * 64,
            schema_version="cycling.v1",
            row_count=row_count,
        ),
    )


class SegmentationSpecTests(unittest.TestCase):
    def test_defaults_and_json_round_trip(self) -> None:
        spec = SegmentationSpec()
        self.assertEqual(spec.method_version, "1.0")
        self.assertEqual(spec.current_threshold_a, 1e-3)
        self.assertEqual(spec.minimum_duration_s, 0.5)
        restored = SegmentationSpec.model_validate_json(spec.model_dump_json())
        self.assertEqual(restored, spec)

    def test_rejects_invalid_thresholds_and_durations(self) -> None:
        with self.assertRaises(ValidationError):
            SegmentationSpec(current_threshold_a=0.0)
        with self.assertRaises(ValidationError):
            SegmentationSpec(minimum_duration_s=-1.0)
        with self.assertRaises(ValidationError):
            SegmentationSpec(unknown_field=1)  # type: ignore[call-arg]


class SegmentationDetectionTests(unittest.TestCase):
    def test_detect_pulses_on_synthetic_cycling_matches_exact_rows_and_dcr(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            dataset = write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)
            samples = repo.scan(dataset).collect()

            pulses = detect_pulses(samples, dataset=dataset, spec=SegmentationSpec())
            self.assertEqual(len(pulses), 1)
            event = pulses[0]
            assert event.baseline is not None
            assert event.relaxation is not None
            self.assertEqual(
                (event.baseline.start_row, event.baseline.stop_row_exclusive), (0, PULSE_START)
            )
            self.assertEqual(
                (event.pulse.start_row, event.pulse.stop_row_exclusive), (PULSE_START, PULSE_STOP)
            )
            self.assertEqual(
                (event.relaxation.start_row, event.relaxation.stop_row_exclusive),
                (PULSE_STOP, dataset.storage.row_count),
            )
            self.assertEqual(event.pulse.cycle_index, 1)
            self.assertEqual(event.pulse.step_index, 2)

            baseline_df = repo.scan_segment(event.baseline).collect()
            pulse_df = repo.scan_segment(event.pulse).collect()
            outcomes = calculate_dcr(
                pulse_df,
                baseline_samples=baseline_df,
                spec=DCRSpec(measurement_times_s=(10.0,)),
            )
            self.assertEqual(len(outcomes), 1)
            self.assertIsInstance(outcomes[0], DCREstimate)
            assert isinstance(outcomes[0], DCREstimate)
            self.assertAlmostEqual(outcomes[0].resistance_ohm, 0.044787, places=5)

    def test_detect_pulses_handles_missing_baseline_missing_relaxation_and_glitches(self) -> None:
        # Rows: 0..4 active charge (no baseline), 5..9 rest, 10 single-sample glitch,
        # 11..15 rest, 16..20 active discharge (no relaxation)
        times = [float(i) for i in range(21)]
        currents = [1.0] * 5 + [0.0] * 5 + [-2.0] + [0.0] * 5 + [-1.5] * 5
        frame = pl.DataFrame({"test_time_second": times, "current_ampere": currents})
        dataset = _make_dataset(frame.height)

        pulses = detect_pulses(
            frame,
            dataset=dataset,
            spec=SegmentationSpec(current_threshold_a=0.05, minimum_duration_s=2.0),
        )
        self.assertEqual(len(pulses), 2)

        first, second = pulses
        self.assertIsNone(first.baseline)
        self.assertEqual((first.pulse.start_row, first.pulse.stop_row_exclusive), (0, 5))
        assert first.relaxation is not None
        self.assertEqual((first.relaxation.start_row, first.relaxation.stop_row_exclusive), (5, 10))

        assert second.baseline is not None
        self.assertEqual((second.baseline.start_row, second.baseline.stop_row_exclusive), (11, 16))
        self.assertEqual((second.pulse.start_row, second.pulse.stop_row_exclusive), (16, 21))
        self.assertIsNone(second.relaxation)

    def test_detect_steps_separates_charge_rest_and_discharge(self) -> None:
        frame = pl.DataFrame(
            {
                "test_time_second": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "current_ampere": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0],
            }
        )
        dataset = _make_dataset(frame.height)
        steps = detect_steps(
            frame,
            dataset=dataset,
            spec=SegmentationSpec(current_threshold_a=0.01, minimum_duration_s=1.5),
        )
        self.assertEqual([step.kind for step in steps], ["charge", "rest", "discharge"])
        self.assertEqual(
            [(step.start_row, step.stop_row_exclusive) for step in steps],
            [(0, 3), (3, 6), (6, 9)],
        )

    def test_detect_cycles_uses_cycle_count_on_synthetic_database(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=1, aging_cycles=2)
            repo = LocalParquetRepository(root)
            rate_dataset = repo.list_datasets(
                cell_id="suite-cell-1-01", protocol_family="rate_capability"
            )[0]
            samples = repo.scan(rate_dataset).collect()

            cycles = detect_cycles(samples, dataset=rate_dataset, spec=SegmentationSpec())
            self.assertEqual([c.cycle_index for c in cycles], [1, 2, 3])
            self.assertEqual(cycles[0].start_row, 0)
            self.assertEqual(cycles[-1].stop_row_exclusive, rate_dataset.storage.row_count)

    def test_repeated_cycle_labels_keep_distinct_source_intervals(self) -> None:
        frame = pl.DataFrame(
            {
                "test_time_second": [float(i) for i in range(6)],
                "current_ampere": [1.0] * 6,
                "cycle_count": [1, 1, 2, 2, 1, 1],
            }
        )
        cycles = detect_cycles(frame, dataset=_make_dataset(6), spec=SegmentationSpec())
        self.assertEqual(
            [(c.cycle_index, c.start_row, c.stop_row_exclusive) for c in cycles],
            [(1, 0, 2), (2, 2, 4), (1, 4, 6)],
        )
        self.assertEqual(len({c.segment_id for c in cycles}), 3)

    def test_invalid_cycle_labels_trigger_current_based_inference_for_entire_trace(self) -> None:
        frame = pl.DataFrame(
            {
                "test_time_second": [float(i) for i in range(8)],
                "current_ampere": [1.0, 1.0, -1.0, -1.0] * 2,
            }
        )
        dataset = _make_dataset(8)
        spec = SegmentationSpec()
        expected = detect_cycles(frame, dataset=dataset, spec=spec)
        self.assertEqual([(c.start_row, c.stop_row_exclusive) for c in expected], [(0, 4), (4, 8)])
        for labels in (
            [9, 9, -1, 9, 9, 9, 9, 9],
            [9, 9, None, 9, 9, 9, 9, 9],
            [1.5] * 8,
            [True] * 8,
        ):
            with self.subTest(labels=labels):
                labeled = frame.with_columns(cycle_count=pl.Series(labels))
                self.assertEqual(detect_cycles(labeled, dataset=dataset, spec=spec), expected)

    def test_detect_cycles_infers_boundaries_without_cycle_count_column(self) -> None:
        # Two charge -> rest -> discharge -> rest cycles without cycle_count
        times = [float(i * 10) for i in range(16)]
        currents = [
            1.0,
            1.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            0.0,
            0.0,
        ]
        frame = pl.DataFrame({"test_time_second": times, "current_ampere": currents})
        dataset = _make_dataset(frame.height)

        cycles = detect_cycles(
            frame,
            dataset=dataset,
            spec=SegmentationSpec(current_threshold_a=0.05, minimum_duration_s=5.0),
        )
        self.assertEqual(len(cycles), 2)
        self.assertEqual(
            (cycles[0].start_row, cycles[0].stop_row_exclusive, cycles[0].cycle_index), (0, 8, 1)
        )
        self.assertEqual(
            (cycles[1].start_row, cycles[1].stop_row_exclusive, cycles[1].cycle_index), (8, 16, 2)
        )

    def test_rejects_mismatched_height_missing_columns_and_bad_timestamps(self) -> None:
        frame = pl.DataFrame({"test_time_second": [0.0, 1.0], "current_ampere": [0.0, 1.0]})
        with self.assertRaises(ValueError):
            detect_pulses(frame, dataset=_make_dataset(3), spec=SegmentationSpec())

        missing_col = pl.DataFrame({"test_time_second": [0.0, 1.0]})
        with self.assertRaises(ValueError):
            detect_pulses(missing_col, dataset=_make_dataset(2), spec=SegmentationSpec())

        non_monotonic = pl.DataFrame({"test_time_second": [2.0, 1.0], "current_ampere": [0.0, 1.0]})
        with self.assertRaises(ValueError):
            detect_pulses(non_monotonic, dataset=_make_dataset(2), spec=SegmentationSpec())

        non_finite = pl.DataFrame(
            {"test_time_second": [0.0, 1.0], "current_ampere": [0.0, float("nan")]}
        )
        with self.assertRaises(ValueError):
            detect_pulses(non_finite, dataset=_make_dataset(2), spec=SegmentationSpec())

    def test_empty_dataset_returns_empty_tuples(self) -> None:
        empty = pl.DataFrame(schema={"test_time_second": pl.Float64, "current_ampere": pl.Float64})
        dataset = _make_dataset(0)
        spec = SegmentationSpec()
        self.assertEqual(detect_steps(empty, dataset=dataset, spec=spec), ())
        self.assertEqual(detect_pulses(empty, dataset=dataset, spec=spec), ())
        self.assertEqual(detect_cycles(empty, dataset=dataset, spec=spec), ())


if __name__ == "__main__":
    unittest.main()
