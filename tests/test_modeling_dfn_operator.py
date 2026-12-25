"""DFN gauge, units, local fields, causal inference, and archived model integrity."""

import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path

ML = all(importlib.util.find_spec(p) is not None for p in ("pybamm", "torch"))
if ML:
    import numpy as np

    from battery.ml import dfn_operator as dfn
    from battery.simulation.solver import Trajectory


@unittest.skipUnless(ML, "install ml extra")
class DFNOperatorTests(unittest.TestCase):
    def test_nonzero_gauge_and_local_identities(self) -> None:
        time = dfn.TIME_S[:3]
        fields = {
            "Negative current collector potential [V]": np.full(3, 0.2),
            "Positive current collector potential [V]": np.full(3, 4.0),
            "Electrolyte potential [V]": np.full((60, 3), 0.1),
        }
        for side, solid, ocp in (("Negative", 0.2, 0.11), ("Positive", 4.0, 3.88)):
            fields[f"{side} electrode potential [V]"] = np.full((20, 3), solid)
            fields[f"{side} electrode open-circuit potential [V]"] = np.full((20, 3), ocp)
            fields[f"{side} electrode reaction overpotential [V]"] = np.full(
                (20, 3), solid - 0.1 - ocp
            )
        trace = Trajectory(time, np.full(3, 3.8), fields, None)
        values = dfn.potentials_mv(trace, dfn=True)
        self.assertEqual(values.shape, (3, 101))
        np.testing.assert_allclose(
            values[1, [0, 59, 60, 79, 80, 99, 100]], [-100, -100, -10, -10, 20, 20, 3800]
        )
        with self.assertRaisesRegex(ValueError, "terminal voltage"):
            dfn.potentials_mv(replace(trace, voltage_v=np.ones(3)), dfn=True)
        fields["Negative electrode reaction overpotential [V]"][1, 2] += 0.1
        with self.assertRaisesRegex(ValueError, "local DFN"):
            dfn.potentials_mv(trace, dfn=True)
        fields["Electrolyte potential [V]"] = np.zeros((3, 60))
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            dfn.potentials_mv(trace, dfn=True)

    def test_real_charge_discharge_and_spatial_variation(self) -> None:
        current = np.array([0.0, 1.0, 2.0, -1.0, -2.0])
        for reference in (True, False):
            result = dfn.solve_mv(current, dfn=reference)
            self.assertGreater(result[2, 100], result[0, 100])
            self.assertLess(result[-1, 100], result[0, 100])
            self.assertTrue(np.all(result[2, 60:80] < 0))
            self.assertTrue(np.all(result[2, 80:100] > 0))
            self.assertGreater(np.ptp(result[2, :60]), 5)
            if reference:
                self.assertGreater(np.ptp(result[2, 60:80]), 5)
            np.testing.assert_allclose(result[0, 60:100], 0, atol=1e-4)

    def test_causal_features_and_frozen_weight_replay(self) -> None:
        drives = np.stack(list(dfn.profiles("train").values()))[:3]
        x = dfn.features(drives)
        # Linear input from zero over 10 s. Normalization by 2 A applies to all inputs.
        tau = np.array(dfn.TAU_S)
        np.testing.assert_allclose(
            x[0, 1, 2:], drives[0, 1] * (1 - tau / 10 * (1 - np.exp(-10 / tau))) / 2
        )
        self.assertAlmostEqual(x[0, 1, 1], 5 * drives[0, 1] / 1200)
        labels = np.broadcast_to(x[..., :1], (*x.shape[:2], 101)).copy()
        design = dfn.Design(steps=3, seeds=(7,))
        model = dfn.fit(design, drives, labels)
        observed = model.corrections_mv(drives)
        np.testing.assert_allclose(observed["linear"], labels, atol=1e-10)
        self.assertGreater(np.abs(observed["neural"]).max(), 0)
        replay = dfn.restore(design, model.arrays())
        prefix = replay.corrections_mv(drives[:, :11])
        for key in observed:
            np.testing.assert_allclose(prefix[key], observed[key][:, :11], atol=1e-7)
            self.assertFalse(replay.corrections_mv(drives * 0)[key].any())
        with self.assertRaises(ValueError):
            dfn.restore(design, {**model.arrays(), "scale_mv": np.zeros(101)})
        for broken in (np.ones((1, 20)), np.array([[0.0, 2.1]]), np.array([[0.0, np.nan]])):
            with self.assertRaises(ValueError):
                dfn.features(broken)

    def test_complete_profile_split_and_report(self) -> None:
        train, test = dfn.profiles("train"), dfn.profiles("test")
        rows = list(train.values()) + list(test.values())
        self.assertEqual(len(np.unique(np.stack(rows), axis=0)), 36)
        record = json.loads(
            (Path(__file__).resolve().parents[1] / "docs/evidence/dfn-operator.json").read_text()
        )
        self.assertEqual(record["training_profiles"], list(train))
        self.assertEqual(record["test_profiles"], list(test))
        for method, values in record["rmse_mv"]["pooled"].items():
            for field, score in values.items():
                errors = [record["paired_rmse_mv"][name][method][field] for name in test]
                self.assertAlmostEqual(np.sqrt(np.mean(np.square(errors))), score)
