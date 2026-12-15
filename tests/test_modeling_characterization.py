"""Analytic characterization fixtures and out-of-domain counterexamples."""

import importlib.util
import unittest

SCIENCE = all(importlib.util.find_spec(p) for p in ("numpy", "scipy"))
if SCIENCE:
    import numpy as np

    from battery.science.statistics import FadeSpec, capacity_trend
    from battery.science.thermodynamics import OCPSpec, pair_ocp
    from battery.science.transport import GITTSpec, estimate_gitt


@unittest.skipUnless(SCIENCE, "install simulation extra")
class CharacterizationTests(unittest.TestCase):
    def test_fade_uses_actual_cycles_and_capacity_current_magnitudes(self) -> None:
        fit = capacity_trend([1, 2, 5], [2, 1.99, 1.96], [1.0, 1.0, 1.0], FadeSpec())
        self.assertAlmostEqual(fit.slope_ah_per_cycle, -0.01)
        self.assertAlmostEqual(fit.retention_fraction, 0.98)
        for currents in ([0.5, 1, 2], [-1, -1, -1]):
            self.assertTrue(
                capacity_trend([1, 2, 5], [2, 1.99, 1.96], currents, FadeSpec()).diagnostics
            )

    def test_half_cell_common_support_and_hysteresis_sign(self) -> None:
        spec = OCPSpec(electrode="positive", temperature_c=25, maximum_stoichiometry_gap=0.51)
        result = pair_ocp([0, 0.5, 1], [4, 3.5, 3], [0.75, 0.25], [3.35, 3.85], spec)
        self.assertEqual(result.stoichiometry, (0.25, 0.5, 0.75))
        np.testing.assert_allclose(result.midpoint_v, [3.8, 3.55, 3.3])
        np.testing.assert_allclose(result.delithiation_minus_lithiation_v, 0.1)
        self.assertTrue(pair_ocp([0, 1], [4, 3], [0.75, 0.25], [3.35, 3.85], spec).diagnostics)

    def test_planar_gitt_handles_ohmic_offset_and_rejects_long_time(self) -> None:
        spec = GITTSpec(geometry="planar_film", thickness_m=1e-5, pulse_duration_s=100)
        times = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
        for sign in (1.0, -1.0):
            transient = 3.5 + sign * (0.03 + 0.002 * np.sqrt(times))
            result = estimate_gitt(
                times,
                sign * np.ones(5),
                transient,
                equilibrium_before_v=3.5,
                equilibrium_after_v=3.5 + sign * 0.001,
                spec=spec,
            )
            self.assertAlmostEqual(result.diffusivity_m2_per_s, 1e-14 / np.pi, delta=1e-24)
            self.assertAlmostEqual(result.r_squared, 1.0)
        for shift, code in ((0.1, "outside_short_time"), (-0.001, "inconsistent_voltage")):
            result = estimate_gitt(
                times,
                np.ones(5),
                3.5 + 0.002 * np.sqrt(times),
                equilibrium_before_v=3.5,
                equilibrium_after_v=3.5 + shift,
                spec=spec,
            )
            self.assertEqual(result.diagnostics[0].code, code)
