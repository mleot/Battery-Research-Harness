"""Verify the versioned DC resistance configuration and calculation kernel."""

import unittest
from datetime import UTC, datetime
from math import expm1
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from pydantic import ValidationError

from battery.data.adapters.parquet import LocalParquetRepository
from battery.domain.provenance import AnalysisProvenance, serialize_resolved_config
from battery.domain.segment import DataSegment
from battery.science.resistance import (
    DCREstimate,
    DCRMeasurement,
    DCRSpec,
    DCRUnavailable,
    attach_dcr_provenance,
    calculate_dcr,
)
from battery.science.segmentation import PulseSegments
from examples.synthetic_cycling import (
    _CURRENT_A,
    _OCV_V,
    _R0_OHM,
    _R1_OHM,
    _SAMPLE_HZ,
    _TAU_S,
    PULSE_START,
    PULSE_STOP,
    write_synthetic_dataset,
)


def _analytic_rc_resistance(elapsed_s: float) -> float:
    return _R0_OHM - _R1_OHM * expm1(-elapsed_s / _TAU_S)


def _synthetic_pulse_frames(
    *, current_a: float = _CURRENT_A, pulse_duration_s: float = 15.0
) -> tuple[pl.DataFrame, pl.DataFrame]:
    baseline_rows = range(PULSE_START)
    baseline = pl.DataFrame(
        {
            "test_time_second": [row / _SAMPLE_HZ for row in baseline_rows],
            "voltage_volt": [_OCV_V] * len(baseline_rows),
            "current_ampere": [0.0] * len(baseline_rows),
            "ambient_temperature_celsius": [25.0] * len(baseline_rows),
        }
    )

    pulse_count = int(round(pulse_duration_s * _SAMPLE_HZ)) + 1
    onset_s = PULSE_START / _SAMPLE_HZ
    pulse_times = [onset_s + index / _SAMPLE_HZ for index in range(pulse_count)]
    pulse_voltages = [
        _OCV_V + current_a * _analytic_rc_resistance(index / _SAMPLE_HZ)
        for index in range(pulse_count)
    ]
    pulse = pl.DataFrame(
        {
            "test_time_second": pulse_times,
            "voltage_volt": pulse_voltages,
            "current_ampere": [current_a] * pulse_count,
            "ambient_temperature_celsius": [25.0] * pulse_count,
        }
    )
    return baseline, pulse


class DCRSpecTests(unittest.TestCase):
    def test_defaults_and_json_round_trip(self) -> None:
        defaults = DCRSpec()
        self.assertEqual(defaults.measurement_times_s, (0.1, 1.0, 10.0))
        self.assertEqual(defaults.method_version, "1.0")
        self.assertEqual(defaults.maximum_baseline_voltage_span_v, 0.005)
        spec = DCRSpec(
            measurement_times_s=(5.0, 0.5),
            interpolation="nearest",
            maximum_baseline_voltage_span_v=None,
        )
        restored = DCRSpec.model_validate_json(spec.model_dump_json())
        self.assertEqual(restored.measurement_times_s, (5.0, 0.5))
        self.assertIsNone(restored.maximum_baseline_voltage_span_v)
        self.assertEqual(restored, spec)

    def test_invalid_settings_are_rejected(self) -> None:
        for settings in (
            {"method_version": "2.0"},
            {"measurement_times_s": []},
            {"measurement_times_s": [0.0]},
            {"measurement_times_s": [float("inf")]},
            {"baseline_window_s": -1.0},
            {"minimum_current_change_a": 0.0},
            {"maximum_interpolation_gap_s": float("nan")},
            {"maximum_baseline_voltage_span_v": 0.0},
            {"maximum_baseline_voltage_span_v": -0.001},
            {"maximum_baseline_voltage_span_v": float("nan")},
            {"interpolation": "cubic"},
            {"dataset_id": "pulse"},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                DCRSpec.model_validate(settings)


class DCRCalculationTests(unittest.TestCase):
    def test_synthetic_single_rc_discharge_matches_analytic_response(self) -> None:
        with TemporaryDirectory() as directory:
            dataset = write_synthetic_dataset(Path(directory) / "fixture")
            repo = LocalParquetRepository(Path(directory) / "fixture")

            segments = PulseSegments(
                baseline=DataSegment(
                    segment_id="rest-1",
                    dataset=dataset,
                    kind="rest",
                    start_row=0,
                    stop_row_exclusive=PULSE_START,
                    cycle_index=1,
                    step_index=1,
                ),
                pulse=DataSegment(
                    segment_id="pulse-1",
                    dataset=dataset,
                    kind="pulse",
                    start_row=PULSE_START,
                    stop_row_exclusive=PULSE_STOP,
                    cycle_index=1,
                    step_index=2,
                ),
            )
            full_frame = repo.scan(dataset).collect()
            baseline_samples = full_frame.slice(
                segments.baseline.start_row,
                segments.baseline.stop_row_exclusive - segments.baseline.start_row,
            )
            pulse_samples = full_frame.slice(
                segments.pulse.start_row,
                segments.pulse.stop_row_exclusive - segments.pulse.start_row,
            )

            spec = DCRSpec()
            attempts = calculate_dcr(pulse_samples, baseline_samples=baseline_samples, spec=spec)
            self.assertEqual(len(attempts), 3)

            for elapsed_s, attempt in zip(spec.measurement_times_s, attempts, strict=True):
                self.assertIsInstance(attempt, DCREstimate)
                assert isinstance(attempt, DCREstimate)
                self.assertEqual(attempt.measurement_time_s, elapsed_s)
                self.assertAlmostEqual(
                    attempt.resistance_ohm, _analytic_rc_resistance(elapsed_s), places=9
                )
                self.assertAlmostEqual(attempt.delta_current_a, _CURRENT_A, places=9)
                self.assertEqual(attempt.temperature_c, 25.0)
                self.assertEqual(attempt.quality, "valid")
                self.assertEqual(attempt.diagnostics, ())
                self.assertIsNone(attempt.area_specific_resistance_ohm_cm2)

            # Pilot acceptance criterion: 10 s estimate is approximately 0.04479 ohm.
            ten_second = attempts[2]
            assert isinstance(ten_second, DCREstimate)
            self.assertAlmostEqual(ten_second.resistance_ohm, 0.04479, places=5)

            wrapped = attach_dcr_provenance(attempts, segments=segments)
            self.assertTrue(all(isinstance(item, DCRMeasurement) for item in wrapped))
            first = wrapped[0]
            assert isinstance(first, DCRMeasurement)
            self.assertEqual(first.segments.pulse.dataset, dataset)

            config_payload, config_sha = serialize_resolved_config(spec)
            provenance = AnalysisProvenance(
                analysis_id="dcr-pilot-1",
                method_name="dcr",
                method_version=spec.method_version,
                code_revision="test-sha",
                input_datasets=(dataset,),
                resolved_config=config_payload,
                resolved_config_sha256=config_sha,
                environment_sha256="0" * 64,
                executed_at=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
            )
            self.assertEqual(provenance.resolved_config["measurement_times_s"], [0.1, 1.0, 10.0])

    def test_truncated_pulse_returns_structured_diagnostic_for_exceeded_time(self) -> None:
        baseline, pulse = _synthetic_pulse_frames(pulse_duration_s=8.0)
        attempts = calculate_dcr(pulse, baseline_samples=baseline, spec=DCRSpec())

        self.assertIsInstance(attempts[0], DCREstimate)
        self.assertIsInstance(attempts[1], DCREstimate)
        self.assertIsInstance(attempts[2], DCRUnavailable)
        assert isinstance(attempts[2], DCRUnavailable)
        self.assertEqual(attempts[2].measurement_time_s, 10.0)
        self.assertEqual(attempts[2].diagnostics[0].code, "truncated_pulse")
        self.assertEqual(attempts[2].diagnostics[0].severity, "error")

    def test_interpolation_gap_limit_linear_and_nearest(self) -> None:
        baseline, pulse = _synthetic_pulse_frames(pulse_duration_s=12.0)
        # Drop samples strictly inside (14.7, 15.3) so target 15.0 s sits in a 0.6 s gap (> 0.2 s).
        gapped = pulse.filter(
            (pl.col("test_time_second") <= 14.7001) | (pl.col("test_time_second") >= 15.2999)
        )

        linear_attempts = calculate_dcr(
            gapped,
            baseline_samples=baseline,
            spec=DCRSpec(
                measurement_times_s=(1.0, 10.0),
                interpolation="linear",
                maximum_interpolation_gap_s=0.2,
            ),
        )
        self.assertIsInstance(linear_attempts[0], DCREstimate)
        self.assertIsInstance(linear_attempts[1], DCRUnavailable)
        assert isinstance(linear_attempts[1], DCRUnavailable)
        self.assertEqual(linear_attempts[1].diagnostics[0].code, "excessive_interpolation_gap")

        # Allowing a 0.7 s gap permits linear interpolation across the same gap.
        relaxed = calculate_dcr(
            gapped,
            baseline_samples=baseline,
            spec=DCRSpec(
                measurement_times_s=(10.0,),
                interpolation="linear",
                maximum_interpolation_gap_s=0.7,
            ),
        )
        self.assertIsInstance(relaxed[0], DCREstimate)
        assert isinstance(relaxed[0], DCREstimate)
        self.assertAlmostEqual(relaxed[0].resistance_ohm, _analytic_rc_resistance(10.0), places=4)

        # Nearest interpolation also respects maximum_interpolation_gap_s (0.3 s > 0.2 s).
        nearest_rejected = calculate_dcr(
            gapped,
            baseline_samples=baseline,
            spec=DCRSpec(
                measurement_times_s=(10.0,),
                interpolation="nearest",
                maximum_interpolation_gap_s=0.2,
            ),
        )
        self.assertIsInstance(nearest_rejected[0], DCRUnavailable)
        assert isinstance(nearest_rejected[0], DCRUnavailable)
        self.assertEqual(nearest_rejected[0].diagnostics[0].code, "excessive_interpolation_gap")

    def test_symmetric_charge_and_discharge_pulses_produce_identical_positive_resistance(
        self,
    ) -> None:
        discharge_base, discharge_pulse = _synthetic_pulse_frames(current_a=-1.5)
        charge_base, charge_pulse = _synthetic_pulse_frames(current_a=+1.5)
        spec = DCRSpec()

        discharge = calculate_dcr(discharge_pulse, baseline_samples=discharge_base, spec=spec)
        charge = calculate_dcr(charge_pulse, baseline_samples=charge_base, spec=spec)

        for d_attempt, c_attempt in zip(discharge, charge, strict=True):
            assert isinstance(d_attempt, DCREstimate)
            assert isinstance(c_attempt, DCREstimate)
            self.assertGreater(d_attempt.resistance_ohm, 0.0)
            self.assertAlmostEqual(d_attempt.resistance_ohm, c_attempt.resistance_ohm, places=12)
            self.assertAlmostEqual(d_attempt.delta_current_a, -c_attempt.delta_current_a, places=12)
            self.assertAlmostEqual(d_attempt.delta_voltage_v, -c_attempt.delta_voltage_v, places=12)

    def test_incomplete_and_missing_baseline_return_structured_diagnostics(self) -> None:
        baseline, pulse = _synthetic_pulse_frames()
        spec = DCRSpec(measurement_times_s=(10.0,), baseline_window_s=1.0)

        missing = calculate_dcr(pulse, baseline_samples=None, spec=spec)
        self.assertIsInstance(missing[0], DCRUnavailable)
        assert isinstance(missing[0], DCRUnavailable)
        self.assertEqual(missing[0].diagnostics[0].code, "missing_baseline")

        # Shortened pre-pulse baseline [4.6, 5.0) for a 1.0 s window (review-framework.md pilot).
        short_baseline = baseline.filter(pl.col("test_time_second") >= 4.5999)
        incomplete = calculate_dcr(pulse, baseline_samples=short_baseline, spec=spec)
        self.assertIsInstance(incomplete[0], DCRUnavailable)
        assert isinstance(incomplete[0], DCRUnavailable)
        self.assertEqual(incomplete[0].diagnostics[0].code, "incomplete_baseline")

        # Pre-pulse gap [4.0, 4.5) ending 0.5 s before onset at 5.0 s.
        gapped_baseline = baseline.filter(pl.col("test_time_second") <= 4.4001)
        gapped = calculate_dcr(pulse, baseline_samples=gapped_baseline, spec=spec)
        self.assertIsInstance(gapped[0], DCRUnavailable)
        assert isinstance(gapped[0], DCRUnavailable)
        self.assertEqual(gapped[0].diagnostics[0].code, "incomplete_baseline")

    def test_area_normalization_and_insufficient_current_step(self) -> None:
        baseline, pulse = _synthetic_pulse_frames()

        asr_spec = DCRSpec(measurement_times_s=(10.0,), normalize_by_area=True)
        missing_area = calculate_dcr(pulse, baseline_samples=baseline, spec=asr_spec)
        self.assertIsInstance(missing_area[0], DCRUnavailable)
        assert isinstance(missing_area[0], DCRUnavailable)
        self.assertEqual(missing_area[0].diagnostics[0].code, "missing_active_area")

        with_area = calculate_dcr(
            pulse, baseline_samples=baseline, spec=asr_spec, active_area_cm2=20.0
        )
        self.assertIsInstance(with_area[0], DCREstimate)
        assert isinstance(with_area[0], DCREstimate)
        self.assertAlmostEqual(
            with_area[0].area_specific_resistance_ohm_cm2,
            with_area[0].resistance_ohm * 20.0,
            places=12,
        )

        tiny_base, tiny_pulse = _synthetic_pulse_frames(current_a=-0.05)
        small_step = calculate_dcr(
            tiny_pulse,
            baseline_samples=tiny_base,
            spec=DCRSpec(measurement_times_s=(10.0,), minimum_current_change_a=0.1),
        )
        self.assertIsInstance(small_step[0], DCRUnavailable)
        assert isinstance(small_step[0], DCRUnavailable)
        self.assertEqual(small_step[0].diagnostics[0].code, "insufficient_current_change")

    def test_measurement_time_change_updates_result_and_config_digest(self) -> None:
        baseline, pulse = _synthetic_pulse_frames()
        spec_1s = DCRSpec(measurement_times_s=(1.0,))
        spec_10s = DCRSpec(measurement_times_s=(10.0,))

        est_1s = calculate_dcr(pulse, baseline_samples=baseline, spec=spec_1s)[0]
        est_10s = calculate_dcr(pulse, baseline_samples=baseline, spec=spec_10s)[0]
        assert isinstance(est_1s, DCREstimate)
        assert isinstance(est_10s, DCREstimate)
        self.assertNotAlmostEqual(est_1s.resistance_ohm, est_10s.resistance_ohm, places=3)

        _, digest_1s = serialize_resolved_config(spec_1s)
        _, digest_10s = serialize_resolved_config(spec_10s)
        self.assertNotEqual(digest_1s, digest_10s)

    def test_non_positive_resistance_is_flagged_suspect(self) -> None:
        baseline, pulse = _synthetic_pulse_frames(current_a=-1.5)
        # Flip voltage sign while keeping discharge current so delta_V / delta_I < 0.
        inverted = pulse.with_columns((2.0 * _OCV_V - pl.col("voltage_volt")).alias("voltage_volt"))
        attempt = calculate_dcr(
            inverted, baseline_samples=baseline, spec=DCRSpec(measurement_times_s=(1.0,))
        )[0]
        self.assertIsInstance(attempt, DCREstimate)
        assert isinstance(attempt, DCREstimate)
        self.assertLess(attempt.resistance_ohm, 0.0)
        self.assertEqual(attempt.quality, "suspect")
        self.assertEqual(attempt.diagnostics[0].code, "non_positive_resistance")
        self.assertEqual(attempt.diagnostics[0].severity, "warning")

    def test_empty_pulse_and_invalid_inputs_are_handled(self) -> None:
        baseline, pulse = _synthetic_pulse_frames()
        empty = pulse.head(0)
        empty_outcomes = calculate_dcr(empty, baseline_samples=baseline, spec=DCRSpec())
        self.assertEqual(len(empty_outcomes), 3)
        self.assertTrue(
            all(
                isinstance(item, DCRUnavailable) and item.diagnostics[0].code == "empty_pulse"
                for item in empty_outcomes
            )
        )

        with self.assertRaises(ValueError):
            calculate_dcr(pulse, baseline_samples=baseline, spec=DCRSpec(), active_area_cm2=0.0)
        with self.assertRaises(ValueError):
            calculate_dcr(
                pulse, baseline_samples=baseline, spec=DCRSpec(), active_area_cm2=float("nan")
            )
        with self.assertRaises(ValueError):
            calculate_dcr(pulse.drop("voltage_volt"), baseline_samples=baseline, spec=DCRSpec())
        with self.assertRaises(ValueError):
            calculate_dcr(
                pulse.with_columns(
                    pl.when(pl.col("test_time_second") == 5.0)
                    .then(None)
                    .otherwise(pl.col("voltage_volt"))
                    .alias("voltage_volt")
                ),
                baseline_samples=baseline,
                spec=DCRSpec(),
            )
        with self.assertRaises(ValueError):
            calculate_dcr(
                pulse.sort("test_time_second", descending=True),
                baseline_samples=baseline,
                spec=DCRSpec(),
            )

    def test_jittered_sampling_interpolates_within_gap_limit(self) -> None:
        # Irregular timestamps around 10 Hz (+23 ms jitter on pulse) so 10.0 s is interpolated.
        baseline, _ = _synthetic_pulse_frames(pulse_duration_s=12.0)
        onset_s = PULSE_START / _SAMPLE_HZ
        jittered_elapsed = [0.0] + [index / _SAMPLE_HZ + 0.023 for index in range(1, 120)]
        pulse = pl.DataFrame(
            {
                "test_time_second": [onset_s + dt for dt in jittered_elapsed],
                "voltage_volt": [
                    _OCV_V + _CURRENT_A * _analytic_rc_resistance(dt) for dt in jittered_elapsed
                ],
                "current_ampere": [_CURRENT_A] * len(jittered_elapsed),
                "ambient_temperature_celsius": [25.0] * len(jittered_elapsed),
            }
        )
        attempt = calculate_dcr(
            pulse, baseline_samples=baseline, spec=DCRSpec(measurement_times_s=(1.0, 10.0))
        )
        for elapsed_s, item in zip((1.0, 10.0), attempt, strict=True):
            self.assertIsInstance(item, DCREstimate)
            assert isinstance(item, DCREstimate)
            self.assertAlmostEqual(
                item.resistance_ohm, _analytic_rc_resistance(elapsed_s), places=4
            )

    def test_boundary_tolerance_large_timestamps_and_internal_baseline_dropout(self) -> None:
        # 1. Exact endpoint tolerance boundary must never raise IndexError.
        baseline = pl.DataFrame(
            {
                "test_time_second": [0.0, 0.2, 0.4, 0.6, 0.8],
                "voltage_volt": [3.75] * 5,
                "current_ampere": [0.0] * 5,
            }
        )
        pulse = pl.DataFrame(
            {
                "test_time_second": [1.0, 2.0],
                "voltage_volt": [3.72, 3.70],
                "current_ampere": [-1.5, -1.5],
            }
        )
        boundary = calculate_dcr(
            pulse,
            baseline_samples=baseline,
            spec=DCRSpec(measurement_times_s=(1.000000001,), baseline_window_s=1.0),
        )[0]
        self.assertIsInstance(boundary, (DCREstimate, DCRUnavailable))

        # 2. Large cumulative timestamps (~231 days) must not falsely truncate.
        t0 = 20_000_000.0
        old_baseline, old_pulse = _synthetic_pulse_frames(pulse_duration_s=12.0)
        shifted_baseline = old_baseline.with_columns(
            (pl.col("test_time_second") + t0 - 5.0).alias("test_time_second")
        )
        shifted_pulse = old_pulse.with_columns(
            (pl.col("test_time_second") + t0 - 5.0).alias("test_time_second")
        )
        aged = calculate_dcr(
            shifted_pulse,
            baseline_samples=shifted_baseline,
            spec=DCRSpec(measurement_times_s=(0.1, 1.0, 10.0)),
        )
        self.assertTrue(all(isinstance(item, DCREstimate) for item in aged))
        assert isinstance(aged[2], DCREstimate)
        self.assertAlmostEqual(aged[2].resistance_ohm, _analytic_rc_resistance(10.0), places=9)

        # 3. Internal dropout inside baseline window [5.0, 10.0) must be rejected.
        sparse_baseline = pl.DataFrame(
            {
                "test_time_second": [5.0, 9.9],
                "voltage_volt": [3.75, 3.75],
                "current_ampere": [0.0, 0.0],
            }
        )
        shifted_pulse_10 = old_pulse.with_columns(
            (pl.col("test_time_second") + 5.0).alias("test_time_second")
        )
        dropout = calculate_dcr(
            shifted_pulse_10,
            baseline_samples=sparse_baseline,
            spec=DCRSpec(measurement_times_s=(1.0,), baseline_window_s=5.0),
        )[0]
        self.assertIsInstance(dropout, DCRUnavailable)
        assert isinstance(dropout, DCRUnavailable)
        self.assertEqual(dropout.diagnostics[0].code, "incomplete_baseline")

    def test_drifting_baseline_matches_review_framework_table(self) -> None:
        baseline, pulse = _synthetic_pulse_frames()
        full_window = baseline.filter(pl.col("test_time_second") >= 3.9999)
        short_window = baseline.filter(pl.col("test_time_second") >= 4.5999)
        self.assertEqual(full_window.height, 10)
        self.assertEqual(short_window.height, 4)

        def add_linear_drift(frame: pl.DataFrame, *, span_v: float = 0.006) -> pl.DataFrame:
            n = frame.height
            offsets = [-span_v * (1.0 - idx / (n - 1)) for idx in range(n)]
            return frame.with_columns(
                (pl.col("voltage_volt") + pl.Series(offsets)).alias("voltage_volt")
            )

        full_drift = add_linear_drift(full_window)
        short_drift = add_linear_drift(short_window)

        # 1. Full, flat: 10 samples, 0 mV span -> valid ~44.787 mOhm
        full_flat_res = calculate_dcr(
            pulse, baseline_samples=full_window, spec=DCRSpec(measurement_times_s=(10.0,))
        )[0]
        assert isinstance(full_flat_res, DCREstimate)
        self.assertEqual(full_flat_res.quality, "valid")
        self.assertEqual(full_flat_res.diagnostics, ())
        self.assertAlmostEqual(full_flat_res.resistance_ohm, 0.044787, places=5)

        # 2. Short, flat: 4 samples, 0 mV span -> incomplete_baseline at 1.0 s, valid at 0.4 s
        short_flat_1s = calculate_dcr(
            pulse, baseline_samples=short_window, spec=DCRSpec(measurement_times_s=(10.0,))
        )[0]
        assert isinstance(short_flat_1s, DCRUnavailable)
        self.assertEqual(short_flat_1s.diagnostics[0].code, "incomplete_baseline")

        short_flat_04s = calculate_dcr(
            pulse,
            baseline_samples=short_window,
            spec=DCRSpec(measurement_times_s=(10.0,), baseline_window_s=0.4),
        )[0]
        assert isinstance(short_flat_04s, DCREstimate)
        self.assertEqual(short_flat_04s.quality, "valid")
        self.assertAlmostEqual(short_flat_04s.resistance_ohm, 0.044787, places=5)

        # 3. Full, 6 mV drifting: 10 samples, 6 mV span -> suspect unstable_baseline, ~42.787 mOhm
        full_drift_res = calculate_dcr(
            pulse, baseline_samples=full_drift, spec=DCRSpec(measurement_times_s=(10.0,))
        )[0]
        assert isinstance(full_drift_res, DCREstimate)
        self.assertEqual(full_drift_res.quality, "suspect")
        self.assertEqual([d.code for d in full_drift_res.diagnostics], ["unstable_baseline"])
        self.assertEqual(full_drift_res.diagnostics[0].severity, "warning")
        self.assertAlmostEqual(full_drift_res.resistance_ohm, 0.042787, places=5)

        # Disabling the threshold or raising it above 6 mV marks the same estimate valid.
        relaxed = calculate_dcr(
            pulse,
            baseline_samples=full_drift,
            spec=DCRSpec(measurement_times_s=(10.0,), maximum_baseline_voltage_span_v=None),
        )[0]
        assert isinstance(relaxed, DCREstimate)
        self.assertEqual(relaxed.quality, "valid")

        # 4. Short, 6 mV drifting: incomplete_baseline at 1.0 s, suspect unstable_baseline at 0.4 s
        short_drift_1s = calculate_dcr(
            pulse, baseline_samples=short_drift, spec=DCRSpec(measurement_times_s=(10.0,))
        )[0]
        assert isinstance(short_drift_1s, DCRUnavailable)
        self.assertEqual(short_drift_1s.diagnostics[0].code, "incomplete_baseline")

        short_drift_04s = calculate_dcr(
            pulse,
            baseline_samples=short_drift,
            spec=DCRSpec(measurement_times_s=(10.0,), baseline_window_s=0.4),
        )[0]
        assert isinstance(short_drift_04s, DCREstimate)
        self.assertEqual(short_drift_04s.quality, "suspect")
        self.assertEqual([d.code for d in short_drift_04s.diagnostics], ["unstable_baseline"])
        self.assertAlmostEqual(short_drift_04s.resistance_ohm, 0.042787, places=5)

    def test_unstable_baseline_combines_with_non_positive_resistance(self) -> None:
        baseline, pulse = _synthetic_pulse_frames(current_a=-1.5)
        full_window = baseline.filter(pl.col("test_time_second") >= 3.9999)
        offsets = [
            -0.006 * (1.0 - idx / (full_window.height - 1)) for idx in range(full_window.height)
        ]
        drifting = full_window.with_columns(
            (pl.col("voltage_volt") + pl.Series(offsets)).alias("voltage_volt")
        )
        inverted = pulse.with_columns((2.0 * _OCV_V - pl.col("voltage_volt")).alias("voltage_volt"))
        attempt = calculate_dcr(
            inverted, baseline_samples=drifting, spec=DCRSpec(measurement_times_s=(1.0,))
        )[0]
        assert isinstance(attempt, DCREstimate)
        self.assertEqual(attempt.quality, "suspect")
        self.assertEqual(
            [d.code for d in attempt.diagnostics],
            ["unstable_baseline", "non_positive_resistance"],
        )
