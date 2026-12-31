"""Measured calibration, independent-cell scoring and interface regression checks."""

import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pydantic import ValidationError

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.simulation.calibration import (
        CellCurve,
        calibrated_program,
        separate_loads,
        withdrawn_ah,
    )
    from battery.tools.cell import (
        CalibrationRequest,
        CalibrationResult,
        PredictionRequest,
        calibrate_cell,
        calibrated_example,
        calibration_example,
        predict_cell,
    )
    from benchmarks.m50_data import HASHES, read_cell


def fixture() -> dict:
    def discharge(i: float) -> dict:
        times = np.arange(0, 18000 / i + 1, 60)
        soc = 1 - times * i / 18000
        return dict(
            time_s=times.tolist(),
            current_a=[-i] * len(times),
            voltage_v=(2.54 + 1.64 * np.sqrt(soc) - 0.04 * i).tolist(),
            temperature_c=25.0,
            rested_voltage_v=4.18,
            rest_s=7200,
        )

    return dict(cell_id="known", source_sha256="a" * 64, slow=discharge(0.5), fast=discharge(2.5))


@unittest.skipUnless(SIM, "install simulation extra")
class CalibrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install api extra")
    def test_calibration_example_contract(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app
        from battery.tools.predict import main

        def cli(*flags: str, payload: dict | None = None) -> tuple[int, str]:
            with (
                patch.object(sys, "argv", ["predict", *flags]),
                patch.object(sys, "stdin", io.StringIO(json.dumps(payload))),
                redirect_stdout(io.StringIO()) as stdout,
                redirect_stderr(io.StringIO()),
            ):
                return main(), stdout.getvalue()

        path = "/v1/calibrations"
        request = calibration_example()
        payload = request.model_dump(mode="json", exclude_unset=True)
        code, example = cli("--calibration-example")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(example), payload)
        with TestClient(app) as client:
            post = client.get("/openapi.json").json()["paths"][path]["post"]
            media = post["requestBody"]["content"]["application/json"]
            self.assertEqual(media["examples"]["synthetic"]["value"], payload)
            for applicable in (True, False):
                if not applicable:
                    payload["slow"]["time_s"] = [t / 2 for t in request.slow.time_s]
                sdk = calibrate_cell(CalibrationRequest.model_validate(payload))
                code, raw = cli("--calibrate", "-", payload=payload)
                self.assertEqual(code, 0 if applicable else 1)
                http = client.post(path, json=payload)
                self.assertEqual(http.status_code, 200)
                for result in (
                    CalibrationResult.model_validate_json(raw),
                    CalibrationResult.model_validate(http.json()),
                ):
                    self.assertEqual(
                        result.provenance.resolved_config_sha256,
                        sdk.provenance.resolved_config_sha256,
                    )
                    self.assertEqual(result.status, "success" if applicable else "not_applicable")
                    if applicable:
                        self.assertAlmostEqual(result.curve.capacity_ah, 5)
                        np.testing.assert_allclose(
                            result.curve.quasi_ocv_v, sdk.curve.quasi_ocv_v, atol=1e-9
                        )
                    else:
                        self.assertIsNone(result.curve)
                        self.assertEqual(result.diagnostics[0].code, "calibration_failed")
            payload["slow"]["current_a"][0] = 0.5
            self.assertEqual(client.post(path, json=payload).status_code, 422)
            with self.assertRaises(SystemExit) as error:
                cli("--calibrate", "-", payload=payload)
            self.assertEqual(error.exception.code, 2)

    def test_units_and_sign(self) -> None:
        np.testing.assert_allclose(withdrawn_ah((0, 1800, 3600), (-1, -2, -1)), [0, 0.75, 1.5])
        with self.assertRaises(ValueError):
            withdrawn_ah((0, 60), (1, 1))
        a, b = np.array([-0.5]), np.array([-2.5])
        e, r = separate_loads(a, b, np.array([3.98]), np.array([3.9]))
        self.assertAlmostEqual(e[0], 4.0)
        self.assertAlmostEqual(r[0], 0.04)
        with self.assertRaises(ValueError):
            separate_loads(a, a, e, e)

    def test_fit_known_curve_and_initial_state(self) -> None:
        result = calibrate_cell(CalibrationRequest.model_validate(fixture()))
        self.assertEqual(result.status, "success", result.diagnostics)
        c = result.curve
        self.assertAlmostEqual(c.capacity_ah, 5.0)
        np.testing.assert_allclose(c.quasi_ocv_v, 2.54 + 1.64 * np.sqrt(c.soc), atol=1e-10)
        np.testing.assert_allclose(c.effective_resistance_ohm, 0.04, atol=1e-10)
        self.assertAlmostEqual(c.initial_soc(2.54 + 1.64 * np.sqrt(0.6)), 0.6)
        with self.assertRaises(ValueError):
            c.initial_soc(4.21)

    def test_switches_and_guardrails(self) -> None:
        req = calibrated_example()
        self.assertEqual(predict_cell(req).provenance.citations[0].methods, ("m50-calibration",))
        options = req.cell_calibration
        curve = options.curve
        base = req.program()
        for capacity, ocv, resistance in (
            (True, False, True),
            (False, True, False),
            (False, False, False),
        ):
            opts = options.model_copy(
                update=dict(use_capacity=capacity, use_ocv=ocv, use_resistance=resistance)
            )
            program, shift, applied = calibrated_program(base, 0.7, 26.0, opts, None)
            q = curve.capacity_ah if capacity else 5
            self.assertAlmostEqual(applied.final_soc, 0.7 - 2.5 * 1200 / 3600 / q)
            self.assertAlmostEqual(program.current_a[0], -2.5 * 5 / q)
            expected = ocv * np.interp(
                0.7, curve.soc, curve.ocv_shift_v
            ) - resistance * 2.5 * np.interp(0.7, curve.soc, curve.resistance_shift_ohm)
            self.assertAlmostEqual(shift[0], expected)
        for bad in (
            {"initial_soc": 0.5},
            {"rest_s": 1},
            {"rest_s": None},
            {"mode": "solid"},
            {"log_ratios": [0.1, 0, 0, 0]},
        ):
            with self.assertRaises(ValidationError):
                PredictionRequest.model_validate({**req.model_dump(), **bad})
        for bad in (
            {"soc": curve.soc[::-1]},
            {"effective_resistance_ohm": [-1] * len(curve.soc)},
            {"ocv_shift_v": [1]},
        ):
            with self.assertRaises(ValidationError):
                CellCurve.model_validate({**curve.model_dump(), **bad})
        extrap = req.model_copy(update={"current_a": (-5.0,) * len(req.time_s)})
        self.assertEqual(predict_cell(extrap).status, "not_applicable")
        allowed = extrap.model_copy(
            update={
                "cell_calibration": options.model_copy(update={"allow_rate_extrapolation": True})
            }
        )
        output = predict_cell(allowed)
        self.assertEqual(output.diagnostics[0].code, "rate_extrapolation")
        self.assertTrue(output.prediction.applied_calibration.rate_extrapolated)
        with self.assertRaises(ValueError):
            calibrated_program(base, 0.15, 26, options, None)

    def test_incomplete_or_unmatched_discharge(self) -> None:
        for key, value in (
            ("rest_s", 120),
            ("temperature_c", 29.0),
            ("current_a", [0.5] * 601),
            ("voltage_v", [4] * 601),
        ):
            request = fixture()
            request["slow"][key] = value
            with self.assertRaises(ValidationError):
                CalibrationRequest.model_validate(request)

    def test_evidence_and_source_identity(self) -> None:
        evidence = json.loads(
            (
                Path(__file__).resolve().parents[1] / "docs/evidence/measured-calibration.json"
            ).read_text()
        )
        self.assertEqual(evidence["source_sha256"], HASHES)
        self.assertEqual(
            evidence["curve"], calibrated_example().cell_calibration.curve.model_dump(mode="json")
        )
        self.assertEqual(
            {(r["cell"], r["step"]) for r in evidence["rows"]},
            {(cell, step) for cell in ("03", "04") for step in (7, 12, 17, 22)},
        )
        for row in evidence["rows"]:
            self.assertNotEqual(HASHES[row["cell"]], evidence["curve"]["source_sha256"])
            self.assertEqual(row["extrapolation"], row["calibration"]["rate_extrapolated"])
            if not row["extrapolation"]:
                self.assertLess(
                    row["full"]["rmse_mv"],
                    min(row["nominal"]["rmse_mv"], row["constant"]["rmse_mv"]),
                )
            if row["step"] == 22:
                self.assertGreater(row["full"]["rmse_mv"], row["nominal"]["rmse_mv"])
        with TemporaryDirectory() as root:
            (Path(root) / "LGM50_cell03.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "revision"):
                read_cell(Path(root), "03")

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install api extra")
    def test_http_fit_and_apply(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        with TestClient(app) as client:
            response = client.post("/v1/calibrations", json=fixture())
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["status"], "success", body["diagnostics"])
            payload = dict(
                cell_calibration=dict(curve=body["curve"]), initial_soc=0.65, current_a=[-1.0] * 81
            )
            prediction = client.post("/v1/predictions", json=payload).json()["prediction"]
            self.assertEqual(prediction["applied_calibration"]["cell_id"], "known")
            self.assertEqual(client.post("/v1/calibrations", json={}).status_code, 422)
