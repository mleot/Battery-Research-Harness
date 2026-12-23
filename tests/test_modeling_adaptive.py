"""Real solver checks for live coupling and guarded prediction transports."""

import importlib.util
import unittest
from unittest.mock import patch

from pydantic import ValidationError

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.ml.adaptive import calibrate, uncertainty
    from battery.ml.conditions import cases
    from battery.ml.state_design import FIELDS
    from battery.simulation.models import ModelSpec, SimulationSpec, build_model
    from battery.simulation.neural import SALT, SOURCE, features
    from battery.simulation.parameters import COORDINATES
    from battery.simulation.solver import SimulationError, Simulator
    from battery.tools.cell import PredictionRequest, describe_predictor, predict_cell
    from battery.tools.ensemble import load_ensemble


@unittest.skipUnless(SIM, "install simulation extra")
class AdaptiveTests(unittest.TestCase):
    def test_splits_and_calibration(self) -> None:
        splits = [cases(s) for s in ("train", "calibration", "test")]
        self.assertEqual([len(s) for s in splits], [240, 48, 72])
        self.assertEqual(len({c.q for group in splits for c in group}), 360)
        grids = [{c.experiment().current_a for c in group} for group in splits]
        self.assertFalse(grids[0] & grids[1] or grids[0] & grids[2] or grids[1] & grids[2])
        a = np.arange(11, dtype=float)
        gate = calibrate(a, 2 * a)
        self.assertEqual((gate.spread_limit_mv, gate.offset_mv), (9, 9))
        req = describe_predictor().example
        self.assertFalse(uncertainty(req, 9, gate).rejections(req))
        self.assertEqual(uncertainty(req, 10, gate).rejections(req), ("ensemble_spread",))
        with self.assertRaises(ValueError):
            calibrate(a, np.array([np.nan] * 11))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "install ml extra")
    def test_training_basis_and_export(self) -> None:
        from battery.ml.condition_training import coefficients, train_member
        from battery.simulation.neural import Network

        x = (np.arange(20) + 0.5) / 20
        target = np.stack([4 + 3 * np.cos(2 * np.pi * x), 2 - np.cos(np.pi * x)])
        y = coefficients(target[None, None])
        np.testing.assert_allclose(y[0, 0], [0, 3, 0, 0, -1, 0, 0, 0], atol=1e-12)
        data = np.random.default_rng(5).normal(size=(3, 5, 13))
        net = Network(**train_member(data, np.broadcast_to(y, (3, 5, 8)), 83, "cpu", epochs=2))
        self.assertEqual(net.predict(data).shape, (3, 5, 8))

    def test_live_source_matches_numeric_and_changes_state(self) -> None:
        case = cases("test")[0]
        q = np.asarray(case.q)
        net = load_ensemble("coupled")[1][0]
        spec = SimulationSpec(
            experiment=case.experiment(),
            initial_soc=case.soc,
            requested_fields=("Voltage [V]", *FIELDS, SALT[1], SOURCE),
        )
        temp = case.temperature_c + 273.15
        result = Simulator(spec, COORDINATES, temperature_k=temp, neural_source=net).solve(q)
        a = result.fields[SOURCE].T.reshape(81, 3, 20)
        np.testing.assert_allclose(a.mean(-1), 0, atol=1e-12)
        np.testing.assert_array_equal(a[:, 1], 0)
        z = net.predict(features(spec, result, q, case.temperature_c)).reshape(81, 2, 4)
        basis = np.cos(np.pi * np.arange(1, 5)[:, None] * (np.arange(20) + 0.5) / 20)
        _, values = build_model(ModelSpec())
        expected = (z @ basis) * (1 - values["Cation transference number"]) / 96485.33212
        np.testing.assert_allclose(a[:, [0, 2]], expected, rtol=1e-7, atol=1e-10)
        plain = spec.model_copy(update={"requested_fields": spec.requested_fields[:-1]})
        low = Simulator(plain, COORDINATES, temperature_k=temp).solve(q)
        self.assertGreater(abs(result.fields[SALT[0]] - low.fields[SALT[0]]).max(), 0.01)
        self.assertGreater(abs(result.voltage_v - low.voltage_v).max(), 1e-6)
        with self.assertRaises(SimulationError):
            Simulator(spec, COORDINATES[::-1], temperature_k=temp, neural_source=net)

    def test_coupled_voltage_sensitivities(self) -> None:
        case = cases("test")[0]
        q = np.asarray(case.q)
        sim = Simulator(
            SimulationSpec(experiment=case.experiment(), initial_soc=case.soc),
            COORDINATES,
            temperature_k=case.temperature_c + 273.15,
            neural_source=load_ensemble("coupled")[1][0],
        )
        gradient = sim.solve(q, derivatives=True).jacobian_v
        for i, delta in enumerate(np.eye(4) * 0.002):
            finite = (sim.solve(q + delta).voltage_v - sim.solve(q - delta).voltage_v) / 0.004
            relative = np.linalg.norm(finite - gradient[:, i]) / np.linalg.norm(finite)
            self.assertLess(relative, 0.002, COORDINATES[i])

    def test_card_and_coupled_fields(self) -> None:
        card = describe_predictor()
        self.assertEqual(
            set(card.modes),
            {
                "spme",
                "dfn",
                "coupled",
                "corrected",
                "solid",
                "spme_data",
                "spme_physics",
                "spme_hybrid",
            },
        )
        for mode in ("corrected", "coupled", "solid"):
            req = card.example.model_copy(update={"mode": mode, "include_fields": True})
            r = predict_cell(req, code_revision="fixture")
            self.assertEqual(r.status, "success", r.diagnostics)
            self.assertEqual(r.provenance.code_revision, "fixture")
            self.assertEqual(r.prediction.used, mode)
            self.assertEqual(r.prediction.uncertainty.calibration_count, 48)
            self.assertEqual(r.weights_sha256, card.weights_sha256)
            fields = r.prediction.concentrations_mol_m3
            self.assertEqual(np.shape(list(fields.values())), (5, 81, 20))

    def test_uncertainty_switches_the_entire_trajectory(self) -> None:
        req = describe_predictor().example.model_copy(
            update={
                "max_spread_mv": 0.0,
                "error_budget_mv": 0.0,
                "fallback": "dfn",
                "include_fields": True,
            }
        )
        r = predict_cell(req)
        self.assertEqual(r.status, "partial", r.diagnostics)
        p = r.prediction
        self.assertEqual(p.fallback_reasons, ("ensemble_spread", "error_budget"))
        self.assertEqual(p.used, "dfn")
        direct = predict_cell(req.model_copy(update={"mode": "dfn"})).prediction
        np.testing.assert_allclose(p.voltage_v, direct.voltage_v, atol=1e-8, rtol=0)
        for name, v in p.concentrations_mol_m3.items():
            np.testing.assert_allclose(v, direct.concentrations_mol_m3[name], atol=1e-5, rtol=0)

    def test_low_load_bypasses_the_ensemble(self) -> None:
        req = PredictionRequest(initial_soc=0.4, current_a=(-0.01,) * 81, mode="coupled")
        with patch("battery.tools.cell.load_ensemble") as loader:
            result = predict_cell(req)
            loader.assert_not_called()
        self.assertEqual(result.prediction.used, "spme")
        self.assertEqual(result.prediction.fallback_reasons, ("outside_rms_current",))
        self.assertIsNone(result.prediction.uncertainty)

    def test_domain_failure_and_invalid_inputs(self) -> None:
        req = describe_predictor().example
        with patch(
            "battery.tools.cell.load_ensemble", side_effect=ValueError("digest mismatch")
        ) as loader:
            r = predict_cell(req.model_copy(update={"initial_soc": 0.29}))
            loader.assert_not_called()
            self.assertEqual(r.prediction.fallback_reasons, ("outside_soc",))
            r = predict_cell(req)
            self.assertEqual(r.prediction.fallback_reasons, ("ensemble_unavailable",))
        with patch("battery.ml.adaptive.constrain", side_effect=ValueError("bad fields")):
            self.assertEqual(predict_cell(req).prediction.fallback_reasons, ("candidate_failed",))
        with patch("battery.ml.adaptive.estimate", side_effect=SimulationError("incomplete")):
            r = predict_cell(req)
            self.assertIsNone(r.prediction)
            self.assertEqual(r.status, "not_applicable")
        for change in (
            {"time_s": [0, 1]},
            {"max_spread_mv": -1},
            {"log_ratios": [0] * 3},
            {"current_a": [float("nan")] * 81},
            {"weights_path": "file"},
        ):
            with self.assertRaises(ValidationError):
                PredictionRequest.model_validate({**req.model_dump(), **change})
        self.assertIn(
            "reversal", req.model_copy(update={"current_a": (1.0,) + req.current_a[1:]}).outside()
        )
        self.assertIn("rms_current", req.model_copy(update={"current_a": (0.0,) * 81}).outside())

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install api extra")
    def test_http_matches_sdk(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        with TestClient(app) as client:
            card = client.get("/v1/predictor").json()
            example = card["example"]
            prediction = client.post("/v1/predictions", json=example)
            self.assertEqual(prediction.status_code, 200)
            sdk = predict_cell(PredictionRequest.model_validate(example))
            self.assertEqual(prediction.json()["prediction"]["used"], "corrected")
            np.testing.assert_allclose(
                prediction.json()["prediction"]["voltage_v"],
                sdk.prediction.voltage_v,
                atol=1e-8,
                rtol=0,
            )
            self.assertEqual(
                client.post("/v1/predictions", json={"current_a": [0]}).status_code, 422
            )
            self.assertIn("/v1/predictions", client.get("/openapi.json").json()["paths"])
