"""Matched DFN and SPMe calibration, analytic gradients and selection."""

from __future__ import annotations

import importlib.util
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

AVAILABLE = all(importlib.util.find_spec(p) for p in ("torch", "pybamm"))
if AVAILABLE:
    import numpy as np

    from battery.ml.anchored import ResidualOperator
    from battery.ml.corrected_operator import BASELINES, bind_methods, confirmed
    from battery.ml.discrepancy import (
        Calibration,
        calibrate,
        decide,
        fit_correction,
        prediction_error,
    )
    from battery.ml.discrepancy_design import DiscrepancySpec
    from battery.ml.recovery_metrics import MatchedScores, MethodScore
    from battery.simulation.parameters import COORDINATES
    from benchmarks.discrepancy_reference import read_reference


@unittest.skipUnless(AVAILABLE, "install ml extras")
class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = DiscrepancySpec()
        self.recipe = self.spec.recipe("pulse", "SPMe")
        self.n = len(self.recipe.experiment.time_s)
        self.t = np.linspace(0, 1, self.n)
        self.q = self.spec.parameters(calibration=True)
        self.data = Calibration(
            self.recipe,
            self.t * 0.001,
            np.outer(self.t, [0.001, -0.002, 0, 0]),
            self.q,
            np.stack([self.difference(x) for x in self.q]),
        )

    def difference(self, q: np.ndarray) -> np.ndarray:
        return self.t * (
            0.001 + 0.001 * q[0] - 0.002 * q[1] + 0.004 * q[0] ** 2 - 0.003 * q[1] * q[2]
        )

    def test_nominal_sign_and_gradient(self) -> None:
        fake = SimpleNamespace(
            spec=self.recipe,
            reference=(),
            coordinates=COORDINATES,
            response=lambda q: (self.t, np.zeros_like(self.data.nominal_j)),
            solve=lambda q: SimpleNamespace(voltage_v=self.t),
        )
        high = SimpleNamespace(
            spec=self.spec.recipe("pulse", "DFN"),
            reference=(),
            coordinates=COORDINATES,
            response=lambda q: (self.t + self.difference(q), self.data.nominal_j),
            solve=lambda q: SimpleNamespace(voltage_v=self.t + self.difference(q)),
        )
        paired = calibrate(fake, high, self.spec, quadratic=True)
        np.testing.assert_allclose(paired.delta_v, self.data.delta_v, atol=1e-15)
        fn = fit_correction(paired, self.spec, "quadratic").bind(fake)
        q = np.asarray([0.17, -0.02, 0.11, -0.12])
        v, j = fn(q)
        np.testing.assert_allclose(v, self.t + self.difference(q), atol=1e-14)
        for i, h in enumerate(np.eye(4) * 1e-5):
            np.testing.assert_allclose(j[:, i], (fn(q + h)[0] - fn(q - h)[0]) / 2e-5, atol=1e-9)
        np.testing.assert_allclose(fn(np.zeros(4))[1], self.data.nominal_j)
        high.spec = self.spec.recipe("wave", "DFN")
        with self.assertRaisesRegex(ValueError, "matched"):
            calibrate(fake, high, self.spec)

    def test_simple_methods_ignore_calibration_labels(self) -> None:
        data = replace(self.data, delta_v=np.full_like(self.data.delta_v, np.nan))
        for name in ("offset", "tangent"):
            model = fit_correction(data, self.spec, name)
            v, j = model.delta(np.zeros(4))
            np.testing.assert_array_equal(v, self.data.nominal_v)
            np.testing.assert_array_equal(
                j, self.data.nominal_j if name == "tangent" else np.zeros_like(j)
            )
        with self.assertRaises(ValueError):
            fit_correction(data, self.spec, "quadratic")

    def test_refuse_wrong_recipe_and_leaked_labels(self) -> None:
        model = fit_correction(self.data, self.spec, "quadratic")
        for recipe in (self.spec.recipe("pulse", "DFN"), self.spec.recipe("wave", "SPMe")):
            with self.assertRaises(ValueError):
                model.bind(SimpleNamespace(spec=recipe, coordinates=COORDINATES))
        for q in (np.full(4, np.nan), np.full(4, 0.26), np.zeros(5)):
            with self.assertRaises(ValueError):
                model.delta(q)
        changed = self.q.copy()
        changed[0] = self.spec.parameters(calibration=False)[0]
        with self.assertRaisesRegex(ValueError, "split"):
            fit_correction(replace(self.data, q=changed), self.spec, "quadratic")
        with self.assertRaises(ValueError):
            DiscrepancySpec(evaluation_seed=self.spec.calibration_seed)

    def test_frozen_network_receives_only_nominal_delta(self) -> None:
        base = SimpleNamespace(
            spec=self.recipe,
            coordinates=COORDINATES,
            reference=(),
            response=lambda q: (self.t, np.zeros((self.n, 4))),
        )
        dfn = SimpleNamespace(
            spec=self.spec.recipe("pulse", "DFN"),
            coordinates=COORDINATES,
            reference=(),
            response=lambda q: (self.t + self.data.nominal_v, self.data.nominal_j),
        )
        data = calibrate(base, dfn, self.spec)
        self.assertIsNone(data.q)
        with self.assertRaises(ValueError):
            fit_correction(data, self.spec, "quadratic")
        correction = fit_correction(data, self.spec, "tangent")
        networks = {k: ResidualOperator(self.n) for k in BASELINES[1:]}
        methods = bind_methods(base, correction, networks)
        for name in BASELINES:
            q = self.q[0]
            v, j = methods[name](q)
            corrected_v, corrected_j = methods[name + "+tangent"](q)
            np.testing.assert_allclose(
                corrected_v - v, self.data.nominal_v + self.data.nominal_j @ q, atol=1e-14
            )
            np.testing.assert_allclose(corrected_j - j, self.data.nominal_j, atol=1e-14)
        with self.assertRaises(ValueError):
            bind_methods(base, fit_correction(self.data, self.spec, "quadratic"), networks)

    def test_noise_pairing_and_fisher(self) -> None:
        obs = self.spec.observations("pulse", 2, self.t)
        np.testing.assert_array_equal(self.t, obs[0])
        np.testing.assert_array_equal(obs[1], self.spec.observations("pulse", 2, self.t)[1])
        self.assertFalse(np.array_equal(obs[1], self.spec.observations("wave", 2, self.t)[1]))
        j = self.data.nominal_j
        result = prediction_error(self.t + 0.001, j * 2, self.t, j)
        self.assertAlmostEqual(result.voltage_rmse_v, 0.001)
        self.assertAlmostEqual(result.jacobian_relative_error, 1.0)
        self.assertAlmostEqual(result.fisher_relative_error, 3.0)
        with self.assertRaises(ValueError):
            prediction_error(self.t, j, self.t, np.zeros_like(j))

    def test_control_digest(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "controls.json"
            path.write_text("{}")
            path.with_suffix(".sha256").write_text("0" * 64)
            with self.assertRaisesRegex(ValueError, "digest"):
                read_reference(path)


@unittest.skipUnless(AVAILABLE, "install ml extras")
class DecisionTests(unittest.TestCase):
    def scores(self, offset: float, tangent: float, quadratic: float) -> MatchedScores:
        return MatchedScores(
            observations=6,
            paired=6,
            methods={
                k: MethodScore(
                    median_absolute_log_error=v,
                    median_by_coordinate=(v,) * 4,
                    bound_hits=4 if k == "SPMe" else 1,
                    failed_fits=0,
                    failed_starts=0,
                )
                for k, v in {
                    "SPMe": 1.0,
                    "offset": offset,
                    "tangent": tangent,
                    "quadratic": quadratic,
                }.items()
            },
        )

    def test_prefer_cheapest_unless_additional_improvement_on_both(self) -> None:
        s = DiscrepancySpec()
        a = self.scores(0.9, 0.85, 0.50)
        b = self.scores(0.9, 0.87, 0.84)
        self.assertEqual(decide(a, b, s).selected, "offset")
        self.assertEqual(decide(a, a, s).selected, "quadratic")
        self.assertIsNone(decide(a, self.scores(0.91, 0.95, 1.2), s).selected)
        self.assertIsNone(decide(a, b.model_copy(update={"paired": 3}), s).selected)

    def test_confirmation_is_per_method_and_requires_two_profiles(self) -> None:
        spec = DiscrepancySpec()

        def group() -> MatchedScores:
            base = self.scores(0.7, 0.8, 0.9)
            return MatchedScores(
                observations=6,
                paired=6,
                methods={
                    key: base.methods["offset" if key.endswith("+tangent") else "SPMe"]
                    for name in BASELINES
                    for key in (name, name + "+tangent")
                },
            )

        pulse, wave = group(), group()
        wave.methods["Voltage+tangent"] = wave.methods["Voltage"]
        result = confirmed({"pulse": pulse, "wave": wave}, spec)
        self.assertEqual(result, {"SPMe": True, "Voltage": False, "Jacobian": True})
        with self.assertRaises(ValueError):
            confirmed({"pulse": pulse}, spec)

    def test_failures_and_bounds_override_score(self) -> None:
        s = DiscrepancySpec()
        for change in ({"failed_fits": 1}, {"failed_starts": 1}, {"bound_hits": 4}):
            a = self.scores(0.94, 0.97, 0.30)
            b = self.scores(0.94, 0.97, 0.30)
            b.methods["quadratic"] = b.methods["quadratic"].model_copy(update=change)
            self.assertIsNone(decide(a, b, s).selected)
