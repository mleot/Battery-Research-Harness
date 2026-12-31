"""Distributions, source separation and independent surface-error checks."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SIM = importlib.util.find_spec("pybamm") is not None
ML = SIM and importlib.util.find_spec("torch") is not None
if SIM:
    import numpy as np

    from battery.ml import application_mixtures as study
    from battery.ml.particle import diffusion_constants
    from benchmarks.application_mixtures import digest, run, settings


@unittest.skipUnless(SIM, "install simulation extra")
class ApplicationMixtureTests(unittest.TestCase):
    def test_equal_family_counts_and_fresh_holdouts(self) -> None:
        train, test = study.design(8, 12)
        self.assertEqual(set(train), set(study.REGIMES))
        self.assertEqual(sum(len(v) for v in test.values()), 72)
        self.assertEqual(len(test["switching"]), 24)
        mixed = train["mixed"]
        np.testing.assert_array_equal(mixed, study.mixed_currents(20, 7203))
        for smooth, pulse, steps, reverse in mixed.reshape(-1, 4, 601):
            self.assertEqual(smooth[-1], 0)
            self.assertTrue(np.any(pulse) and pulse[1] == pulse[-1] == 0)
            self.assertEqual(len(np.unique(steps[1:])), 5)
            self.assertTrue(np.all(np.diff(abs(steps[1:])) <= 0))
            self.assertLess(reverse[1] * reverse[-1], 0)
        self.assertTrue(all(v.shape == (20, 601) for v in train.values()))
        for n in (0, 7, True):
            with self.assertRaises(ValueError):
                study.design(n, 4)

    def test_duplicate_even_at_training_precision(self) -> None:
        _, test = study.design(4, 4)
        repeated = test["cc"][:1].copy()
        repeated[:, 0] = -0.0
        repeated[:, 1] += 1e-10
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.check_disjoint([repeated, test["cc"]])

    def test_recorded_summary_and_normalization(self) -> None:
        path = (
            Path(__file__).resolve().parents[1] / "docs/evidence/application-mixtures/report.json"
        )
        report = json.loads(path.read_text())
        rows = report["runs"]
        self.assertEqual(study.summarize(rows), report["summary"])
        example = report["trace"]
        ref = np.array(example["reference_mol_m3"])
        for row in rows:
            expected = np.mean([row["profiles"][k] for k in study.APPLICATIONS])
            self.assertAlmostEqual(row["scores"]["application"], expected)
            if row["spec"]["seed"] == example["seed"]:
                pred = example["predictions_mol_m3"][row["regime"]]
                self.assertAlmostEqual(
                    row["profiles"]["pulse"][0], 100 * np.mean(abs(ref - pred)) / np.ptp(ref)
                )
        with self.assertRaisesRegex(ValueError, "incomplete"):
            study.summarize(rows[:-1] + rows[:1])
        rows[0]["spec"]["width"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched"):
            study.summarize(rows)

    @unittest.skipUnless(ML, "install ML extra")
    def test_high_capacity_opt_in(self) -> None:
        spec = settings(1000, 10000, True, "fixed", None, None)
        self.assertEqual(
            (spec.width, spec.steps, spec.points, spec.time_std, spec.data_weight),
            (200, 500000, 5000, 100, 1000),
        )
        self.assertEqual(settings(1000, 10000, True, "annealing", 5, 10).data_weight, 10)
        with self.assertRaises(ValueError):
            settings(120, 1200, True, "fixed", None, None)

    @unittest.skipUnless(ML, "install ML extra")
    def test_training_and_heldout_loader(self) -> None:
        # Synthetic tensors exercise the real optimizer and the archive boundary.
        import pybamm

        train, test = study.design(4, 4)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in train.items():
                np.savez(
                    root / f"{name}.npz",
                    x=rows[:4],
                    virtual=rows[4:],
                    y=np.zeros((4, 21, 601)),
                    initial=15000,
                    constants=diffusion_constants(),
                )
            for key, values in list(test.items()):
                test[key + "_surface"] = 15000 + values
            np.savez(root / "test.npz", **test)
            (root / "design.json").write_text(
                json.dumps(
                    dict(
                        archives={p.name: digest(p) for p in root.glob("*.npz")},
                        version=1,
                        labels=4,
                        virtual=4,
                        pybamm=pybamm.__version__,
                    )
                )
            )
            result = run(root, root / "fit", steps=1)
            self.assertEqual([c["paper_id"] for c in result["citations"]], ["brendel", "chen"])
            self.assertEqual(len(result["runs"]), 9)
            self.assertTrue(all(len(r["profiles"]["switching"]) == 24 for r in result["runs"]))
            (root / "test.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                run(root, root / "again", steps=1)
            self.assertFalse((root / "again").exists())
