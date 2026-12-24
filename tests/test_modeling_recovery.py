"""Synthetic invariants for local profiles, fresh draws and paired scoring."""

from __future__ import annotations

import importlib.util
import unittest
from dataclasses import replace

AVAILABLE = all(importlib.util.find_spec(p) for p in ("pybamm", "torch"))
if AVAILABLE:
    import numpy as np

    from battery.domain.parameter import ScalarParameter
    from battery.domain.provenance import ArtifactRef
    from battery.ml.datasets import MLDatasetManifest, SplitSpec, Trajectories
    from battery.ml.pilot import Recovery, protocol
    from battery.ml.profile import ProfileSpec, correct_offset, fit_profile
    from battery.ml.recovery import RecoverySpec
    from battery.ml.recovery_metrics import (
        MatchedScores,
        MethodScore,
        choose_basis,
        meets_target,
        score,
    )
    from battery.simulation.inference import ParameterFitSpec, fit_parameters
    from battery.simulation.parameters import COORDINATES, DEFINITIONS


@unittest.skipUnless(AVAILABLE, "install the ml extra")
class ProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sim = protocol("pulse", 0.95)
        held_out = protocol("wave")
        self.manifest = MLDatasetManifest(
            dataset_id="analytic",
            simulations=(self.sim, held_out),
            reference=tuple(
                ScalarParameter(parameter_id=k, unit=DEFINITIONS[k].unit, value=1.0)
                for k in COORDINATES
            ),
            split=SplitSpec(seed=43, train=tuple(range(16)), test=(16,)),
            samples=ArtifactRef(
                artifact_id="test",
                media_type="application/x-npz",
                uri="test",
                content_sha256="a" * 64,
            ),
        )
        rng = np.random.default_rng(43)
        q = rng.uniform(-0.25, 0.25, (17, 4))
        self.nominal = np.linspace(4.0, 3.6, 81)
        self.j0 = rng.normal(0, 0.1, (81, 4))
        values = [self.exact(x) for x in q]
        programs = [self.sim] * 16 + [held_out]
        self.data = Trajectories(
            np.asarray(self.sim.experiment.time_s),
            np.array([p.experiment.current_a for p in programs]),
            q,
            np.array([v for v, j in values]),
            np.array([j for v, j in values]),
            np.array([0] * 16 + [1]),
        )

    def exact(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Within-electrode interaction, cubic and quartic terms in a known waveform.
        x, y, z, w = q
        v = self.nominal + self.j0 @ q + 0.08 * (x * z + y**2 * w + w**4)
        j = self.j0 + 0.08 * np.array([z, 2 * y * w, x, y**2 + 4 * w**3])
        return v, j

    def test_analytic_recovery_and_no_test_leakage(self) -> None:
        settings = ProfileSpec(basis="quartic")
        model = fit_profile(self.data, self.manifest, self.sim, self.nominal, self.j0, settings)
        q = np.array([0.0, -0.12, 0.08, 0.17])
        v, j = self.exact(q)
        prediction, derivative = model.response(q)
        np.testing.assert_allclose(prediction, v, atol=1e-13, rtol=0)
        np.testing.assert_allclose(derivative, j, atol=1e-13, rtol=0)
        self.data.voltage_v[-1] += 10
        self.data.jacobian_v[-1] *= 5
        repeat = fit_profile(self.data, self.manifest, self.sim, self.nominal, self.j0, settings)
        np.testing.assert_array_equal(repeat.coefficients_v, model.coefficients_v)
        fit = fit_parameters(
            model.response, v, self.manifest.reference, ParameterFitSpec(starts=((0.0,) * 4,))
        )
        np.testing.assert_allclose([p.log_ratio for p in fit.estimates], q, atol=1e-9)

    def test_exact_anchor_and_derivatives_for_both_bases(self) -> None:
        for basis in ("quartic", "tanh"):
            model = fit_profile(
                self.data, self.manifest, self.sim, self.nominal, self.j0, ProfileSpec(basis=basis)
            )
            v, j = model.response(np.zeros(4))
            np.testing.assert_allclose(v, self.nominal, atol=1e-14)
            np.testing.assert_allclose(j, self.j0, atol=1e-14)
            q = np.array([0.08, -0.07, 0.05, -0.06])
            for direction, derivative in zip(np.eye(4), model.response(q)[1].T, strict=True):
                h = 1e-5
                diff = (
                    model.response(q + h * direction)[0] - model.response(q - h * direction)[0]
                ) / (2 * h)
                np.testing.assert_allclose(diff, derivative, atol=1e-9)
            with self.assertRaisesRegex(ValueError, "fit box"):
                model.response(np.ones(4))

    def test_invalid_profile_and_rank(self) -> None:
        spec = ProfileSpec(basis="quartic")
        with self.assertRaisesRegex(ValueError, "no training rows"):
            fit_profile(self.data, self.manifest, protocol("wave"), self.nominal, self.j0, spec)
        identical = self.data.q.copy()
        identical[:-1] = 0
        with self.assertRaisesRegex(ValueError, "insufficient independent"):
            fit_profile(
                replace(self.data, q=identical),
                self.manifest,
                self.sim,
                self.nominal,
                self.j0,
                spec,
            )
        reversed_coordinates = self.manifest.model_copy(
            update={"reference": self.manifest.reference[::-1]}
        )
        with self.assertRaisesRegex(ValueError, "in order"):
            fit_profile(self.data, reversed_coordinates, self.sim, self.nominal, self.j0, spec)

    def test_voltage_correction_preserves_derivatives(self) -> None:
        offset = np.linspace(-0.02, 0.02, len(self.nominal))
        fixed = correct_offset(self.exact, self.nominal + offset)
        q = self.data.q[0]
        v, j = fixed(q)
        np.testing.assert_allclose(v, self.exact(q)[0] + offset)
        np.testing.assert_array_equal(j, self.exact(q)[1])

    def test_fresh_draws_and_paired_noise(self) -> None:
        dev = RecoverySpec(stage="development")
        confirm = RecoverySpec(stage="confirmation")
        self.assertTrue(
            set(map(tuple, dev.parameters())).isdisjoint(map(tuple, confirm.parameters()))
        )
        clean, noisy = dev.observations(0, self.nominal)
        np.testing.assert_array_equal(clean[1], self.nominal)
        np.testing.assert_array_equal(noisy[1], dev.observations(0, self.nominal)[1][1])
        self.assertFalse(np.array_equal(noisy[1], confirm.observations(0, self.nominal)[1][1]))

    def test_unpaired_failures_and_selection(self) -> None:
        q = self.data.q[0]
        v = self.exact(q)[0]
        settings = ParameterFitSpec(starts=((0.0,) * 4,))
        good = fit_parameters(self.exact, v, self.manifest.reference, settings)
        bad = fit_parameters(
            self.exact,
            v,
            self.manifest.reference,
            settings.model_copy(update={"max_evaluations": 1}),
        )
        row = Recovery(row=0, truth=q, noise_sd_v=0, fits={"B": good, "quartic": bad})
        result = score([row])
        self.assertEqual(result.paired, 0)
        self.assertEqual(result.methods["quartic"].failed_starts, 1)
        self.assertFalse(meets_target(result, "quartic", 0.1))

        def scores(poly: float, net: float) -> MatchedScores:
            base = MethodScore(
                median_absolute_log_error=0.1,
                median_by_coordinate=(0.1,) * 4,
                bound_hits=1,
                failed_starts=0,
                failed_fits=0,
            )
            return MatchedScores(
                observations=2,
                paired=2,
                methods={
                    "B": base,
                    "quartic": base.model_copy(
                        update={"median_absolute_log_error": poly, "bound_hits": 0}
                    ),
                    "tanh": base.model_copy(update={"median_absolute_log_error": net}),
                },
            )

        self.assertEqual(choose_basis([scores(0.001, 0.06), scores(0.08, 0.07)]), "tanh")
        self.assertTrue(meets_target(scores(0.08, 0.07), "quartic", 0.1))
        self.assertFalse(meets_target(scores(0.08, 0.07), "tanh", 0.1))
