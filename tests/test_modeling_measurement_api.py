"""Opt-in measured residual and calibrated transport interface checks."""

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.ml.measured_dynamics import predict
    from battery.tools.cell import describe_predictor
    from battery.tools.measured import (
        CURVE_SHA256,
        EXAMPLE,
        MeasuredRequest,
        MeasuredResult,
        load_curve,
        predict_measured,
    )
    from battery.tools.transport_confidence import predict_confident


@unittest.skipUnless(SIM, "install simulation extra")
class MeasurementInterfaceTests(unittest.TestCase):
    def test_frozen_curve_matches_the_measured_study(self) -> None:
        root = Path(__file__).resolve().parents[1]
        evidence = json.loads((root / "docs/evidence/measured-dynamics.json").read_text())
        training = load_curve()
        for key, value in training.model_dump(mode="json").items():
            self.assertEqual(value, evidence[key])
        self.assertEqual(training.curve.source_sha256, evidence["source_sha256"]["02"])
        for current in (-0.5, -2.5):
            request = EXAMPLE.model_copy(update=dict(current_a=(current,) * len(EXAMPLE.time_s)))
            expected = predict(training.curve, request.drive())
            result = predict_measured(request, code_revision="test-build")
            self.assertEqual(result.status, "success")
            self.assertEqual(result.prediction.used, "dynamic")
            self.assertEqual(result.provenance.citations[0].methods, ("m50-calibration",))
            self.assertEqual(result.provenance.code_revision, "test-build")
            self.assertEqual(result.training, training)
            self.assertEqual(result.curve_sha256, CURVE_SHA256)
            self.assertEqual(result.provenance.input_artifacts[0].content_sha256, CURVE_SHA256)
            np.testing.assert_allclose(result.prediction.voltage_v, expected.dynamic_v)
            np.testing.assert_allclose(result.prediction.spme_v, expected.spme_v)
            self.assertEqual(MeasuredResult.model_validate_json(result.model_dump_json()), result)

    def test_default_and_ineligible_lg_discharge_skip_the_curve(self) -> None:
        default = MeasuredRequest(**EXAMPLE.model_dump(exclude={"mode"}))
        with patch(
            "battery.tools.measured.load_curve", side_effect=AssertionError("unneeded weights")
        ):
            result = predict_measured(default)
            self.assertEqual(result.status, "success")
            self.assertEqual(result.prediction.used, "spme")
            self.assertFalse(result.provenance.input_artifacts)
            for change, reason in (
                (dict(initial_soc=0.75), "outside_initial_soc"),
                (dict(preceding_rest_s=None), "outside_rest"),
                (dict(temperature_c=24), "outside_temperature"),
                (dict(current_a=(-1.0,) * 5), "outside_load"),
                (dict(time_s=(0, 90, 120), current_a=(-0.5,) * 3), "outside_sampling"),
                (dict(time_s=(0, 45), current_a=(-0.5, -0.5)), "outside_duration"),
            ):
                with self.subTest(change=change):
                    request = MeasuredRequest(**(EXAMPLE.model_dump() | change))
                    result = predict_measured(request)
                    self.assertEqual(result.status, "partial")
                    self.assertIn(reason, result.prediction.fallback_reasons)
                    self.assertEqual(result.prediction.used, "spme")
                    self.assertEqual(result.prediction.time_s, request.time_s)
                    self.assertEqual(result.prediction.voltage_v, result.prediction.spme_v)
                    self.assertIsNone(result.training)

    def test_no_extrapolation_or_cross_family_serving(self) -> None:
        payload = EXAMPLE.model_dump()
        with self.assertRaises(ValidationError):
            MeasuredRequest(**EXAMPLE.model_dump(exclude={"family"}))
        for change in (
            dict(family="FZJ_INR21700"),
            dict(allow_extrapolation=True),
            dict(curve={}),
            dict(temperature_c=35),
            dict(time_s=(0, 1205), current_a=(-1, -1)),
            dict(current_a=(-4,) * 5),
            dict(current_a=(1, 2)),
        ):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                MeasuredRequest(**(payload | change))

    def test_asset_corruption_cutoff_and_failed_solver(self) -> None:
        with patch("battery.tools.measured.CURVE_SHA256", "invalid"):
            result = predict_measured(EXAMPLE)
            self.assertEqual(result.prediction.fallback_reasons, ("curve_unavailable",))
            self.assertEqual(result.prediction.used, "spme")
            self.assertIsNone(result.curve_sha256)
        candidate = predict(load_curve().curve, EXAMPLE.drive())
        bad = candidate.model_copy(update=dict(dynamic_v=(4.21, *candidate.dynamic_v[1:])))
        with patch("battery.tools.measured.predict_dynamics", return_value=bad):
            result = predict_measured(EXAMPLE)
            self.assertEqual(result.prediction.fallback_reasons, ("corrected_voltage_cutoff",))
            self.assertEqual(result.prediction.voltage_v, candidate.spme_v)
            self.assertEqual(result.provenance.citations[0].methods, ("chen2020",))
        with patch("battery.tools.measured.predict_dynamics", side_effect=ValueError("cutoff")):
            result = predict_measured(EXAMPLE)
            self.assertEqual(result.status, "not_applicable")
            self.assertEqual(result.diagnostics[0].code, "physics_failed")
            self.assertIsNone(result.prediction)

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install api extra")
    def test_sdk_card_cli_http_agree(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        client = TestClient(app)
        cli = [sys.executable, "-m", "battery.tools.predict"]
        card = describe_predictor()
        for name, example, handler in (
            ("confident", card.confidence_example, predict_confident),
            ("measured", card.measured_example, predict_measured),
        ):
            route = f"/v1/predictions/{name}"
            raw = subprocess.check_output([*cli, f"--{name}-example"])
            self.assertEqual(json.loads(raw), example.model_dump(mode="json", exclude_unset=True))
            payload = json.loads(subprocess.check_output([*cli, f"--{name}", "-"], input=raw))
            expected = handler(example).model_dump(mode="json")
            response = client.post(route, json=json.loads(raw))
            self.assertEqual(response.status_code, 200)
            for result in (payload, response.json()):
                self.assertEqual(result["prediction"], expected["prediction"])
                self.assertEqual(
                    result["provenance"]["resolved_config_sha256"],
                    expected["provenance"]["resolved_config_sha256"],
                )
            self.assertEqual(
                client.post(
                    route, json=dict(json.loads(raw), allow_extrapolation=True)
                ).status_code,
                422,
            )
        other = dict(EXAMPLE.model_dump(mode="json"), family="FZJ_INR21700")
        self.assertEqual(client.post("/v1/predictions/measured", json=other).status_code, 422)
        fallback = dict(card.confidence_example.model_dump(mode="json"), error_budget_mv=0)
        reply = client.post("/v1/predictions/confident", json=fallback).json()
        self.assertEqual(reply["prediction"]["used"], "spme")
        self.assertIn("error_budget", reply["prediction"]["fallback_reasons"])
