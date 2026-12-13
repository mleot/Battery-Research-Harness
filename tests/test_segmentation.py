"""Verify pulse and cycle detection over explicit cycling samples."""

import unittest

import polars as pl
from pydantic import ValidationError

from battery.domain.dataset import DatasetRef
from battery.science.segmentation import (
    PulseWindow,
    RowInterval,
    SegmentationSpec,
    detect_cycles,
    detect_pulses,
    pulse_segments_for_window,
)


def _trace(
    steps: list[tuple[float, float]], *, sample_interval_s: float = 0.1, cycle: int = 1
) -> pl.DataFrame:
    """Piecewise-constant current; each step logs from its start, plus one final sample."""
    times, currents = [], []
    start_s = 0.0
    for duration_s, current_a in steps:
        count = round(duration_s / sample_interval_s)
        times.extend(start_s + index * sample_interval_s for index in range(count))
        currents.extend([current_a] * count)
        start_s += duration_s
    times.append(start_s)
    currents.append(steps[-1][1])
    return pl.DataFrame(
        {
            "test_time_second": times,
            "voltage_volt": [3.7] * len(times),
            "current_ampere": currents,
            "cycle_count": pl.Series([cycle] * len(times), dtype=pl.Int32),
        }
    )


def _dataset(row_count: int) -> DatasetRef:
    return DatasetRef(
        dataset_id="ds",
        revision=2,
        modality="cycling",
        origin="simulated",
        storage_uri="ds.parquet",
        content_sha256="b" * 64,
        schema_version="cycling.v1",
        row_count=row_count,
    )


class PulseDetectionTests(unittest.TestCase):
    def test_hppc_style_pulse_has_adjacent_baseline_and_relaxation(self) -> None:
        samples = _trace([(5.0, 0.0), (15.0, -1.5), (10.0, 0.0)])
        (window,) = detect_pulses(samples, spec=SegmentationSpec())
        self.assertEqual(window.baseline, RowInterval(start_row=0, stop_row_exclusive=50))
        self.assertEqual(window.pulse, RowInterval(start_row=50, stop_row_exclusive=200))
        self.assertEqual(window.relaxation, RowInterval(start_row=200, stop_row_exclusive=301))
        self.assertAlmostEqual(window.onset_time_s, 5.0)
        self.assertAlmostEqual(window.duration_s, 15.0)
        self.assertEqual(window.current_a, -1.5)

    def test_charge_and_discharge_pulses_keep_their_sign(self) -> None:
        samples = _trace([(2.0, 0.0), (10.0, -1.0), (5.0, 0.0), (10.0, 0.75), (5.0, 0.0)])
        discharge, charge = detect_pulses(samples, spec=SegmentationSpec())
        self.assertEqual((discharge.current_a, charge.current_a), (-1.0, 0.75))
        self.assertEqual(discharge.relaxation, charge.baseline)

    def test_back_to_back_pulses_without_rest_have_no_shared_baseline(self) -> None:
        samples = _trace([(2.0, 0.0), (10.0, -1.0), (10.0, 1.0), (5.0, 0.0)])
        first, second = detect_pulses(samples, spec=SegmentationSpec())
        self.assertIsNotNone(first.baseline)
        self.assertIsNone(first.relaxation)
        self.assertIsNone(second.baseline)
        self.assertIsNotNone(second.relaxation)

    def test_current_level_change_beyond_tolerance_splits_pulses(self) -> None:
        samples = _trace([(2.0, 0.0), (5.0, -1.0), (5.0, -2.0), (2.0, 0.0)])
        self.assertEqual(len(detect_pulses(samples, spec=SegmentationSpec())), 2)
        merged = detect_pulses(samples, spec=SegmentationSpec(current_tolerance_a=1.5))
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0].duration_s, 10.0)

    def test_duration_bounds_exclude_cycling_steps_and_glitches(self) -> None:
        samples = _trace([(2.0, 0.0), (0.5, -1.0), (2.0, 0.0), (600.0, -1.0), (2.0, 0.0)])
        self.assertEqual(detect_pulses(samples, spec=SegmentationSpec()), ())
        (long_step,) = detect_pulses(samples, spec=SegmentationSpec(maximum_duration_s=900.0))
        self.assertAlmostEqual(long_step.duration_s, 600.0)

    def test_pulse_running_to_end_of_data_uses_last_sample(self) -> None:
        samples = _trace([(2.0, 0.0), (5.0, -1.0)])
        (window,) = detect_pulses(samples, spec=SegmentationSpec())
        self.assertIsNone(window.relaxation)
        self.assertAlmostEqual(window.duration_s, 5.0)

    def test_noise_below_threshold_is_rest(self) -> None:
        samples = _trace([(2.0, 0.01), (5.0, -1.0), (2.0, -0.02)])
        (window,) = detect_pulses(samples, spec=SegmentationSpec())
        self.assertIsNotNone(window.baseline)
        self.assertIsNotNone(window.relaxation)

    def test_invalid_inputs(self) -> None:
        self.assertEqual(detect_pulses(_trace([(1.0, 0.0)]).head(0), spec=SegmentationSpec()), ())
        with self.assertRaisesRegex(ValueError, "current_ampere"):
            detect_pulses(_trace([(1.0, 0.0)]).drop("current_ampere"), spec=SegmentationSpec())
        with self.assertRaisesRegex(ValueError, "finite"):
            detect_pulses(
                pl.DataFrame({"test_time_second": [0.0, 1.0], "current_ampere": [0.0, None]}),
                spec=SegmentationSpec(),
            )
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            detect_pulses(
                pl.DataFrame({"test_time_second": [1.0, 0.0], "current_ampere": [0.0, 0.0]}),
                spec=SegmentationSpec(),
            )
        with self.assertRaises(ValidationError):
            SegmentationSpec(minimum_duration_s=10.0, maximum_duration_s=5.0)
        with self.assertRaises(ValidationError):
            PulseWindow(
                baseline=RowInterval(start_row=0, stop_row_exclusive=4),
                pulse=RowInterval(start_row=5, stop_row_exclusive=9),
                onset_time_s=0.5,
                duration_s=1.0,
                current_a=-1.0,
            )

    def test_window_binds_to_dataset_rows_with_offset(self) -> None:
        samples = _trace([(5.0, 0.0), (15.0, -1.5), (10.0, 0.0)])
        (window,) = detect_pulses(samples, spec=SegmentationSpec())
        segments = pulse_segments_for_window(
            window,
            dataset=_dataset(row_count=1000),
            segment_id_prefix="ds@r2:pulse-1",
            row_offset=100,
            cycle_index=3,
        )
        self.assertEqual(segments.pulse.segment_id, "ds@r2:pulse-1:pulse")
        self.assertEqual((segments.pulse.start_row, segments.pulse.stop_row_exclusive), (150, 300))
        self.assertEqual(segments.baseline.kind, "rest")
        self.assertEqual(segments.relaxation.stop_row_exclusive, 401)
        self.assertEqual(segments.pulse.cycle_index, 3)
        with self.assertRaises(ValidationError):
            pulse_segments_for_window(
                window, dataset=_dataset(row_count=250), segment_id_prefix="ds"
            )


class CycleDetectionTests(unittest.TestCase):
    def test_contiguous_cycle_runs_in_row_order(self) -> None:
        samples = pl.concat([_trace([(1.0, 0.0)], cycle=cycle) for cycle in (1, 1, 2, 4)])
        cycles = detect_cycles(samples)
        self.assertEqual([c.cycle_index for c in cycles], [1, 2, 4])
        self.assertEqual(cycles[0].rows, RowInterval(start_row=0, stop_row_exclusive=22))
        self.assertEqual(cycles[-1].rows.stop_row_exclusive, samples.height)

    def test_missing_or_invalid_cycle_channel(self) -> None:
        self.assertEqual(detect_cycles(_trace([(1.0, 0.0)]).head(0)), ())
        with self.assertRaisesRegex(ValueError, "cycle_count"):
            detect_cycles(_trace([(1.0, 0.0)]).drop("cycle_count"))
        with self.assertRaisesRegex(ValueError, "non-negative"):
            detect_cycles(_trace([(1.0, 0.0)], cycle=-1))


if __name__ == "__main__":
    unittest.main()
