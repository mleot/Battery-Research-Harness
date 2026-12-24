"""Nonlinear salt balance, causal voltage readout and guarded transport modes."""

import importlib.util
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from pydantic import ValidationError

SIM = importlib.util.find_spec("pybamm") is not None
ML = SIM and importlib.util.find_spec("torch") is not None
if SIM:
    import numpy as np

    from battery.ml.adaptive import TRANSPORT
    from battery.ml.spme_design import forcing, inputs, operators, reference
    from battery.ml.spme_dynamics import DT, rollout
    from battery.simulation.spme_operator import LIQUID, SOLID, cell, linear_states
    from battery.tools.cell import (
        TRANSPORT_EXAMPLE,
        RadiusRequest,
        ReplayRequest,
        describe_predictor,
        predict_cell,
        replay_cell,
    )
    from battery.tools.ensemble import load_transport


@unittest.skipUnless(SIM, "install simulation extra")
class TransportTests(unittest.TestCase):
    def test_signed_current_and_readout(self) -> None:
        model = cell(0.55, 25.0)
        i = np.repeat(np.array([[-2.0], [0.0], [2.0]]), 121, axis=1)
        solid, z = linear_states(model, i, DT)
        np.testing.assert_allclose(z @ model.mass, 0, atol=1e-10)
        np.testing.assert_allclose(
            solid[1], np.broadcast_to(model.initial[SOLID], solid[1].shape), atol=1e-10
        )
        self.assertLess(solid[0, -1, 5], solid[1, -1, 5])
        self.assertGreater(solid[2, -1, 5], solid[1, -1, 5])
        self.assertGreater(z[0, -1, 0], 0)
        self.assertLess(z[2, -1, 0], 0)
        for j in (0, 2):
            salt, voltage, grad, base = reference((i[j], 0.55, 25.0))
            np.testing.assert_allclose(
                model.voltage(solid[j], salt, i[j]), voltage, atol=2e-6, rtol=0
            )
            np.testing.assert_allclose(
                base + np.sum(grad * (salt - 1 - z[j]), axis=1), voltage, atol=2e-6, rtol=0
            )
            self.assertGreater(np.max(abs(base - voltage)), 1e-4)
        with self.assertRaises(ValueError):
            linear_states(model, i, 0)

    def test_causal_conservation(self) -> None:
        model = cell(0.4, 15.0)
        members = load_transport("spme_hybrid")[0]
        i = forcing(1, 234)[0]
        _, salt, volts = rollout(model, i, members)
        _, prefix, v = rollout(model, i[:41], members)
        np.testing.assert_allclose(prefix, salt[:, :41], atol=1e-10)
        np.testing.assert_allclose(v, volts[:, :41], atol=1e-10)
        np.testing.assert_allclose(salt @ model.mass, 1, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(salt[:, 0], 1)
        self.assertGreater(np.max(abs(salt[1] - salt[2])), 1e-6)

    def test_modes_fields_and_replay(self) -> None:
        card = describe_predictor()
        exact = predict_cell(
            card.transport_example.model_copy(update={"mode": "spme", "include_fields": True})
        ).prediction
        for mode in TRANSPORT:
            req = card.transport_example.model_copy(update={"mode": mode, "include_fields": True})
            result = predict_cell(req)
            self.assertEqual(result.status, "success", result.diagnostics)
            self.assertEqual(result.prediction.used, mode)
            self.assertEqual(result.weights_sha256, card.transport_weights_sha256)
            self.assertEqual(result.prediction.uncertainty.calibration_count, 24)
            fields = result.prediction.concentrations_mol_m3
            self.assertEqual(np.shape(list(fields.values())), (5, 7, 20))
            for key in list(fields)[:2]:
                np.testing.assert_allclose(
                    fields[key], exact.concentrations_mol_m3[key], atol=0.002, rtol=0
                )
            replay = replay_cell(
                ReplayRequest(
                    profile=req, samples=dict(time_s=req.time_s, voltage_v=exact.voltage_v)
                )
            )
            self.assertLess(replay.score.rmse_mv, 0.1)
            self.assertGreater(replay.score.rmse_mv, 0)
            with self.assertRaises(ValidationError):
                RadiusRequest(
                    profile=card.transport_example.model_copy(update={"mode": mode}),
                    observations_v=exact.voltage_v,
                )

    def test_fallback(self) -> None:
        for change, reason in (
            (dict(max_spread_mv=0.0), "ensemble_spread"),
            (dict(error_budget_mv=0.0), "error_budget"),
            (dict(initial_soc=0.35), "outside_soc"),
            (dict(time_s=(0, 1, 200, 205, 350, 355, 600)), "outside_time_grid"),
            (dict(log_ratios=(0.1, 0, 0, 0)), "outside_log_ratios"),
        ):
            req = TRANSPORT_EXAMPLE.model_copy(update=change)
            result = predict_cell(req)
            self.assertEqual(result.prediction.used, "spme")
            self.assertIn(reason, result.prediction.fallback_reasons)
            ref = predict_cell(req.model_copy(update={"mode": "spme"}))
            np.testing.assert_allclose(result.prediction.voltage_v, ref.prediction.voltage_v)
        with patch("battery.tools.ensemble.TRANSPORT_SHA256", "invalid"):
            self.assertEqual(
                predict_cell(TRANSPORT_EXAMPLE).prediction.fallback_reasons,
                ("ensemble_unavailable",),
            )

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install api extra")
    def test_cli_and_http(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        cli = [sys.executable, "-m", "battery.tools.predict"]
        payload = subprocess.check_output([*cli, "--transport-example"])
        result = json.loads(subprocess.check_output([*cli, "--request", "-"], input=payload))
        http = TestClient(app).post("/v1/predictions", json=json.loads(payload))
        self.assertEqual(http.status_code, 200)
        self.assertEqual(result["prediction"], http.json()["prediction"])
        self.assertEqual(result["prediction"]["used"], "spme_hybrid")


@unittest.skipUnless(ML, "install ml extra")
class TransportLossTests(unittest.TestCase):
    def test_exact_nonlinear_flux_and_integrated_residual(self) -> None:
        import torch

        from battery.ml.spme_training import remainder, residual

        m = cell(0.55, 25.0)
        i = forcing(1, 1)[0]
        c = reference((i, 0.55, 25.0))[0]
        s, z = linear_states(m, i[None], DT)
        g = remainder(torch.tensor(c), torch.tensor(m.left)).numpy()
        rhs = np.asarray(m.rhs(m.states(s[0], c), i[None]))[LIQUID].T / m.porosity
        np.testing.assert_allclose((c + g) @ m.a.T + i[:, None] * m.b, rhs, atol=1e-10)
        tensors = {k: torch.tensor(v) for k, v in operators().items()}
        x = torch.tensor(z[0])
        direct = residual(torch.tensor(c - 1) - x, x, tensors)
        linear = residual(torch.zeros_like(x), x, tensors)
        self.assertLess(float(direct.norm()), 0.25 * float(linear.norm()))

    def test_independent_loss_blocks(self) -> None:
        from battery.ml.spme_training import Training, train

        x = forcing(1, 4)
        c, v, g, b = reference((x[0], 0.55, 25.0))
        virtual = inputs(forcing(4, 12))
        batch = dict(
            **inputs(x),
            **operators(),
            virtual_z=virtual["z"],
            virtual_x=virtual["x"],
            salt=c[None],
            voltage=v[None],
            gradient=g[None],
            base=b[None],
        )
        spec = Training(steps=4, counts=(1,), seeds=(5,))
        base = train(batch, spec, "cpu")
        shifted = train({**batch, "voltage": batch["voltage"] + 0.01}, spec, "cpu")
        empty = train(
            {**batch, "virtual_z": virtual["z"] * 0, "virtual_x": virtual["x"] * 0}, spec, "cpu"
        )
        np.testing.assert_array_equal(base["trunk"][0], shifted["trunk"][0])
        np.testing.assert_array_equal(base["trunk"][1], empty["trunk"][1])
        self.assertFalse(np.array_equal(base["trunk"][2], shifted["trunk"][2]))
        self.assertFalse(np.array_equal(base["trunk"][2], empty["trunk"][2]))
