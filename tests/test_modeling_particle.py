"""Regression checks for the Brendel-style SPM loss ablation and offline SDK."""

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

    from battery.ml.particle import (
        RADII,
        SECONDS,
        application_currents,
        operator_field,
        random_currents,
        reference_field,
        surface_nmapes,
        switching_currents,
    )
    from battery.ml.particle_prediction import assess_candidate, inventory_error
    from battery.tools.particle import (
        CONTROL_DIGEST,
        DIGEST,
        EXAMPLE,
        ParticleRequest,
        predict_particle,
    )


@unittest.skipUnless(SIM, "install simulation extra")
class ParticleTests(unittest.TestCase):
    def test_reference_charge_balance_and_sign(self) -> None:
        for sign in (-1, 0, 1):
            current = np.r_[0.0, np.full(600, sign)]
            field = reference_field(current)
            self.assertEqual(field.shape, (21, 601))
            np.testing.assert_allclose(field[:, 0], 15522.2114, atol=0.001)
            self.assertLess(inventory_error(field, current), 0.1)
            if sign:
                self.assertGreater(sign * (field[-1, -1] - field[0, -1]), 250)
                self.assertGreater(sign * (field[0, -1] - field[0, 0]), 750)
            else:
                np.testing.assert_allclose(field, field[0, 0], atol=1e-6)

    def test_grf_and_score(self) -> None:
        a = random_currents(0.1, 3, 40)
        np.testing.assert_array_equal(a, random_currents(0.1, 3, 40))
        np.testing.assert_array_equal(a[:, [0, -1]], 0)
        self.assertGreater(np.std(np.diff(a)), np.std(np.diff(random_currents(1, 3, 40))))
        currents = np.vstack(list(application_currents().values()))
        self.assertEqual(np.unique(currents, axis=0).shape, (16, 601))
        ref = np.stack([SECONDS, 2 * SECONDS])
        np.testing.assert_allclose(surface_nmapes(ref + 6, ref), [1, 0.5])
        with self.assertRaises(ValueError):
            surface_nmapes(ref, np.zeros_like(ref))

    def test_sparse_output_still_checks_interior_and_challenge(self) -> None:
        profiles = switching_currents(24, 9041)
        self.assertEqual(profiles.shape, (24, 601))
        np.testing.assert_array_equal(profiles[:, 0], 0)
        self.assertEqual(set(np.unique(profiles)), {-2.5, -1.0, 0.0, 1.0, 2.5})
        spec = ParticleRequest(time_s=(0, 600), current_a=(0, 0))
        members = np.full((3, 21, 601), 15522.0)
        members[0, -1, 301] += 200
        _, spread, error, reasons = assess_candidate(members, np.zeros(601), spec)
        self.assertGreater(spread, 50)
        self.assertLess(error, 50)
        self.assertEqual(reasons, ["ensemble_spread"])

    def test_contract(self) -> None:
        for t, i in (
            ([0, 599], [0, -1]),
            ([0, 600], [1, 0]),
            ([0, 600], [0, 3]),
            ([0, 600], [0, 1, 2]),
            ([0, 2, 1, 600], [0] * 4),
        ):
            with self.assertRaises(ValidationError):
                ParticleRequest(time_s=t, current_a=i)
        with self.assertRaises(ValidationError):
            ParticleRequest(time_s=[0, 600], current_a=[0, 0], initial_soc=0.8)

    def test_control_setting_on_first_switching_profile(self) -> None:
        with self.assertRaises(ValidationError):
            ParticleRequest(time_s=(0, 600), current_a=(0, 0), length_scale=1.0, temporal_std=100)
        current = switching_currents(1, 9041)[0]
        for mode in ("hybrid", "data", "physics"):
            req = ParticleRequest(time_s=SECONDS, current_a=current, mode=mode, temporal_std=10)
            result = predict_particle(req)
            self.assertEqual(result.weights_sha256, CONTROL_DIGEST)
            self.assertEqual(result.temporal_std, 10)
            self.assertEqual(result.data_weight, 0.0 if mode == "physics" else 1.0)
            self.assertEqual(len(result.prediction.surface_mol_m3), 601)

    def test_export_and_fallback(self) -> None:
        for mode in ("data", "physics", "hybrid"):
            for length in (1.0, 0.1):
                result = predict_particle(
                    ParticleRequest(
                        mode=mode,
                        length_scale=length,
                        time_s=(0, 600),
                        current_a=(0, 0),
                        include_field=True,
                    )
                )
                self.assertEqual(result.weights_sha256, DIGEST)
                self.assertEqual(result.prediction.used, mode)
                self.assertEqual(
                    [c.paper_id for c in result.provenance.citations], ["brendel", "chen"]
                )
                self.assertEqual(len(result.prediction.radius_fraction), 21)
                np.testing.assert_allclose(result.prediction.field_mol_m3, 15522.2114, atol=0.001)
        reference = predict_particle(EXAMPLE.model_copy(update={"mode": "spm"}))
        for option, reason in (
            ("max_inventory_error_mol_m3", "inventory_error"),
            ("max_spread_mol_m3", "ensemble_spread"),
        ):
            result = predict_particle(EXAMPLE.model_copy(update={option: 0.0}))
            self.assertEqual(result.status, "partial")
            self.assertIn(reason, result.prediction.fallback_reasons)
            self.assertEqual(result.prediction.used, "spm")
            self.assertEqual([c.paper_id for c in result.provenance.citations], ["chen"])
            np.testing.assert_allclose(
                result.prediction.surface_mol_m3, reference.prediction.surface_mol_m3
            )
        with patch("battery.tools.particle.CONTROL_DIGEST", "bad"):
            result = predict_particle(EXAMPLE)
            self.assertEqual(result.prediction.fallback_reasons, ("weights_unavailable",))

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install api extra")
    def test_http_and_cli(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        cli = [sys.executable, "-m", "battery.tools.predict"]
        payload = subprocess.check_output([*cli, "--particle-example"])
        response = TestClient(app).post("/v1/particles", json=json.loads(payload))
        self.assertEqual(response.status_code, 200)
        result = json.loads(subprocess.check_output([*cli, "--particle", "-"], input=payload))
        self.assertEqual(result["prediction"], response.json()["prediction"])
        self.assertEqual(result["weights_sha256"], CONTROL_DIGEST)
        self.assertEqual(result["temporal_std"], 10)


@unittest.skipUnless(ML, "install ml extra")
class TrainingTests(unittest.TestCase):
    def test_exact_residual(self) -> None:
        import torch

        from battery.ml.particle_training import collocation, residuals

        # u = r² + 6 alpha t solves spherical diffusion with gradient 2 at r=1.
        class Manufactured:
            branch = torch.ones(1, 601, 2) / 601

            def radial(self, x: torch.Tensor) -> torch.Tensor:
                return torch.cat((x.square(), torch.ones_like(x)), dim=1)[None]

            def temporal(self, x: torch.Tensor) -> torch.Tensor:
                return torch.cat((torch.ones_like(x), 3 * x), dim=1)[None]

        r, t = collocation(32, "cpu")
        pde, flux = residuals(Manufactured(), torch.ones(2, 601), r, t, 0.5, 2.0)
        self.assertLess(float(pde.abs().max()), 1e-5)
        self.assertLess(float(flux.abs().max()), 2e-5)

    def test_isolation_and_numpy_parity(self) -> None:
        import torch

        from battery.ml.particle_training import Operators, Training, train

        spec = Training(3, 16, 8, 10.0, counts=(1,), weights=(1.0,), seeds=(42,))
        x = random_currents(0.1, 1, 31)
        virtual = random_currents(0.1, 5, 32)
        labels = np.ones((1, 21, 601))

        def fit(pool: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
            return train(spec, pool, x, y, (0.5, 0.6), "cpu")

        weights = fit(virtual, labels)
        inverted = fit(virtual, -labels)
        no_physics = fit(0 * virtual, labels)
        for key, v in weights.items():
            np.testing.assert_array_equal(v[0], inverted[key][0])
            np.testing.assert_array_equal(v[1], no_physics[key][1])
        self.assertFalse(np.array_equal(weights["branch"][2], inverted["branch"][2]))
        net = Operators(spec)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        torch_field = net.field(
            torch.from_numpy(x),
            torch.linspace(0, 1, 21)[:, None],
            torch.linspace(0, 1, 601)[:, None],
        )
        field = operator_field(weights, 0.0, x, RADII)
        np.testing.assert_allclose(field, 1000 * torch_field.detach().numpy(), atol=0.002)
        np.testing.assert_array_equal(field[..., 0], 0)
        center = torch.zeros(1, 1, requires_grad=True)
        self.assertEqual(float(torch.autograd.grad(net.radial(center).sum(), center)[0]), 0)
