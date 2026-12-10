"""Verify the versioned DC resistance method configuration."""

import unittest

from pydantic import ValidationError

from battery.science.resistance import DCRSpec


class DCRSpecTests(unittest.TestCase):
    def test_defaults_and_json_round_trip(self) -> None:
        defaults = DCRSpec()
        self.assertEqual(defaults.measurement_times_s, (0.1, 1.0, 10.0))
        self.assertEqual(defaults.method_version, "1.0")
        spec = DCRSpec(measurement_times_s=(5.0, 0.5), interpolation="nearest")
        restored = DCRSpec.model_validate_json(spec.model_dump_json())
        self.assertEqual(restored.measurement_times_s, (5.0, 0.5))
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
            {"interpolation": "cubic"},
            {"dataset_id": "pulse"},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                DCRSpec.model_validate(settings)
