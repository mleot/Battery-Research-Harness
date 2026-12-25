"""Cell-level independence, discharge signs and replay of the measured benchmark."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ML = all(importlib.util.find_spec(k) for k in ("numpy", "torch", "scipy"))
if ML:
    import numpy as np

    from battery.ml import cell_holdout as study
    from benchmarks import hnei_holdout as bench

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence/hnei-holdout"


@unittest.skipUnless(ML, "install ml extra")
class HoldoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.full((len(study.CYCLES), len(study.TIMES)), 3.7)
        self.train = {k: self.y for k in study.TRAIN}

    def test_windows_use_discharge_origin_and_seconds(self) -> None:
        t = np.arange(-12, 1212, 12, dtype=float)
        i = np.where(t < 0, 1.4, -4.2)
        v = 4 - 0.0003 * t
        actual = study.discharge_window(t + 2300, i, v)
        np.testing.assert_allclose(actual.voltage_v, 4 - 0.0003 * study.TIMES)
        for a, b, c in [
            (t, -i, v),
            (t, i * 1000, v),
            (t[:-1], i[:-1], v[:-1]),
            (t, i, v[:-1]),
            (t[::2], i[::2], v[::2]),
            (t, i, np.full_like(t, np.nan)),
        ]:
            with self.assertRaises(ValueError):
                study.discharge_window(a, b, c)
        i[10] = 0
        with self.assertRaises(ValueError):
            study.discharge_window(t, i, v)

    def test_circuit_units_and_identifiable_curve(self) -> None:
        features = study.features(study.CYCLES)
        self.assertAlmostEqual(features[-1, -1, 1], 1.4)
        self.assertAlmostEqual(features[0, 3, 2], 1 - np.exp(-1))
        design = study.basis(features)
        target = design @ np.array([4, 0.04, 0.3, 0.1, 0.02, 0.01])
        np.testing.assert_allclose(design @ study.circuit(target), target, atol=1e-9)
        self.assertTrue((np.diff(target, axis=1) < 0).all())

    def test_reject_cross_split_labels_and_wrong_selection(self) -> None:
        self.assertEqual(sorted(study.TRAIN + study.VALIDATION + study.TEST), list(bench.IDS))
        with self.assertRaises(ValueError):
            study.fit({**self.train, study.TEST[0]: self.y}, "fixed", 113, 2)
        predictions = {k: self.y + 0.01 for k in study.METHODS}
        predictions["pcgrad"] = self.y
        selected, _ = study.select(predictions, {k: self.y for k in study.VALIDATION})
        self.assertEqual(selected, "pcgrad")
        with self.assertRaises(ValueError):
            study.select(predictions, {k: self.y for k in study.TEST})

    def test_zero_physics_weight_and_fixed_control(self) -> None:
        data = study.fit(self.train, "data", 113, steps=3)
        fixed = study.fit(self.train, "fixed", 113, steps=3)
        self.assertEqual(data.history[0]["weights"]["circuit"], 0)
        self.assertEqual(fixed.history[0]["weights"]["circuit"], 1)
        self.assertEqual(data.history[0]["losses"], fixed.history[0]["losses"])
        self.assertFalse(np.array_equal(data.predict(), fixed.predict()))

    def test_cell_macro_rmse(self) -> None:
        scores = study.score(self.y, {"a": self.y + 0.002, "b": self.y - 0.004}, "ab")
        self.assertAlmostEqual(scores["mean_rmse_mv"], 3)
        self.assertAlmostEqual(scores["peak_mv"], 4)
        self.assertAlmostEqual(scores["bias_mv"], 1)

    def test_source_and_duplicate_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "HNEI.zip"
            path.write_bytes(b"untrusted")
            with self.assertRaisesRegex(ValueError, "digest"):
                bench.verified(path)
        with patch.object(bench, "read_cell", return_value=np.arange(24).reshape(3, 8)):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                bench.read_split(None, "ab", set(), [])

    def test_frozen_results(self) -> None:
        r = json.loads((ROOT / "report.json").read_text())
        weights = ROOT / "weights.npz"
        self.assertEqual(hashlib.sha256(weights.read_bytes()).hexdigest(), r["weights_sha256"])
        self.assertEqual(r["sha256"], bench.DIGEST)
        self.assertEqual(
            r["selected"], min(r["validation"], key=lambda m: r["validation"][m]["mean_rmse_mv"])
        )
        test = {k: np.array(v) for k, v in r["observed_v"].items()}
        with np.load(weights, allow_pickle=False) as state:
            for arm in study.ARMS:
                predictions = []
                for seed in study.SEEDS:
                    prefix = f"{arm}.{seed}."
                    w = {
                        k.removeprefix(prefix): state[k]
                        for k in state.files
                        if k.startswith(prefix)
                    }
                    predictions.append(study.Fit(arm, seed, [], w).predict())
                np.testing.assert_allclose(
                    np.mean(predictions, axis=0), r["predictions_v"][arm], atol=2e-6, rtol=0
                )
        for k, row in r["test"].items():
            scores = study.score(np.array(r["predictions_v"][k]), test, study.TEST)
            self.assertAlmostEqual(row["mean_rmse_mv"], scores["mean_rmse_mv"])
