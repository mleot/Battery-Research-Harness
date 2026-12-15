"""Numerical and split regressions for both Colab studies."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

AVAILABLE = all(importlib.util.find_spec(p) for p in ("pybamm", "torch"))
if AVAILABLE:
    import numpy as np
    import torch

    from battery.data.adapters.eis_aging import parse_cell, read_aging
    from battery.ml.aging import (
        AgingSpec,
        evaluate_forecast,
        prepare_fold,
        shape_penalty,
        train_forecast,
    )
    from battery.ml.anchored import Anchor, OperatorStudy, TrainingSet, train_operator


@unittest.skipUnless(AVAILABLE, "install ml extras")
class AgingTests(unittest.TestCase):
    def test_eis_units_and_alignment(self) -> None:
        summary = np.ones((400, 9))
        summary[:, 0] = np.arange(1, 401)
        summary[:, 2:5] = [2.2, 0.044, 51]
        spectra = np.ones((400 * 62, 7))
        spectra[:, 0] = np.repeat(summary[:, 0], 62)
        spectra[:, 1] = np.tile(np.arange(62), 400)
        spectra[:, 2] = spectra[:, 1] + 1
        spectra[:, 5:] = [0.034, -0.002]
        hz, x, y = parse_cell(summary, spectra)
        np.testing.assert_allclose(x[0, [0, 1, 2, 64]], [0.044, 51, 0.034, -0.002])
        self.assertEqual((hz[-1], y[-1]), (62.0, 2.2))
        spectra[3, 0] = 2
        with self.assertRaises(ValueError):
            parse_cell(summary, spectra)
        with TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "invalid.zip"
            invalid.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                read_aging(invalid)

    def test_no_future_or_test_cell_leakage(self) -> None:
        x = np.arange(90.0).reshape(3, 10, 3)
        y = np.tile(np.arange(10.0, 0.0, -1), (3, 1))
        spec = AgingSpec(history=3, horizon=2, epochs=1)
        f = prepare_fold(x, y, 1, spec)
        np.testing.assert_array_equal(f.train, [0, 2])
        self.assertEqual(f.targets.shape, (3, 6))
        self.assertAlmostEqual(f.targets[1, 0], 6 / 9)
        self.assertAlmostEqual(f.persistence[1, 0], 8 / 9)
        x[1, 3:] += 900
        y[1, 3:] = 100
        g = prepare_fold(x, y, 1, spec)
        np.testing.assert_array_equal(f.windows[:, 0], g.windows[:, 0])
        np.testing.assert_array_equal(f.windows[f.train], g.windows[g.train])
        for reg in (True, False):
            pred = train_forecast(f, spec, regularized=reg, device="cpu")[1]
            self.assertEqual(pred.shape, (6,))
            self.assertTrue(np.isfinite(pred).all())

        pred = train_forecast(f, spec, regularized=False, device="cpu", fade=True)[1]
        self.assertTrue(np.all(pred <= f.persistence[f.test]))

    def test_tolerance_curvature_and_percentage_points(self) -> None:
        s = AgingSpec(recovery_tolerance=0.01)
        flat = torch.tensor([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])
        self.assertEqual(float(shape_penalty(flat, s)), 0.0)
        self.assertGreater(float(shape_penalty(torch.tensor([[0.8, 0.85, 0.9]]), s)), 0)
        self.assertGreater(float(shape_penalty(torch.tensor([[1.0, 0.99, 0.85]]), s)), 0)
        self.assertAlmostEqual(evaluate_forecast(np.ones(4), np.full(4, 0.99), s).rmse_pp, 1.0)


@unittest.skipUnless(AVAILABLE, "install ml extras")
class OperatorTests(unittest.TestCase):
    def test_leaked_factor(self) -> None:
        with self.assertRaises(ValueError):
            OperatorStudy(test_factor=0.95)

    def test_tangent_and_autodiff(self) -> None:
        rng = np.random.default_rng(16)
        anchor = Anchor(rng.normal(size=8), rng.normal(size=8), rng.normal(size=(8, 4)))
        data = TrainingSet(*(rng.normal(size=s) for s in [(3, 8), (3, 4), (3, 8), (3, 8, 4)]))
        for derivatives in (True, False):
            model = train_operator(
                data, OperatorStudy(epochs=1), derivatives=derivatives, device="cpu"
            )
            response = model.bind(anchor)
            v, j = response(np.zeros(4))
            np.testing.assert_array_equal(v, anchor.voltage_v)
            np.testing.assert_array_equal(j, anchor.jacobian_v)
            q = np.array([0.13, -0.21, 0.06, -0.08])
            for i, h in enumerate(np.eye(4) * 1e-5):
                finite = (response(q + h)[0] - response(q - h)[0]) / 2e-5
                np.testing.assert_allclose(finite, response(q)[1][:, i], atol=1e-8)
