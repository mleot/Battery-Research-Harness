"""Analytic inventory, gradient diagnostics and reproducible particle sweeps."""

import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

ML = all(importlib.util.find_spec(p) is not None for p in ("pybamm", "torch"))
if ML:
    import numpy as np
    import torch

    from battery.ml.balancing import METHODS
    from battery.ml.particle import application_currents
    from battery.ml.particle_adaptive import Trial, fit, inventory_error
    from benchmarks.particle_adaptive import run
    from benchmarks.state_fit import digest


@unittest.skipUnless(ML, "install ml extra")
class ParticleAdaptiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = Trial(
            steps=3, labels=2, points=8, width=6, record_every=1, inventory_weight=0.1
        )
        self.pool = application_currents()["cc"]
        self.x = application_currents()["pulse"][:2]
        self.y = np.broadcast_to(np.linspace(0, 1, 601), (2, 21, 601)).copy()
        self.constants = (0.5, 0.6)

    def test_volume_inventory_and_charging_sign(self) -> None:
        # I = ±2t. Its normalized integral is ±t². For field r² the average is 3/5.
        t = torch.linspace(0, 1, 601, dtype=torch.float64)
        r = torch.linspace(0, 1, 21, dtype=torch.float64)
        current = torch.stack((2 * t, -2 * t))
        field = 1.5 * r[:, None].square() * t.square()
        field = torch.stack((field, -field))
        error = inventory_error(field, current, *self.constants)
        self.assertLess(float(error.abs().max()), 2e-5)
        reversed_sign = inventory_error(field, -current, *self.constants)
        self.assertAlmostEqual(float(reversed_sign[0, -1]), 1.8, places=4)
        self.assertAlmostEqual(float(reversed_sign[1, -1]), -1.8, places=4)
        with self.assertRaises(ValueError):
            inventory_error(field[..., :-1], current, *self.constants)

    def test_all_policies_share_initialization_and_preserve_diagnostics(self) -> None:
        first = None
        for method in METHODS:
            with self.subTest(method=method):
                spec = replace(self.spec, method=method)
                weights, details = fit(spec, self.pool, self.x, self.y, self.constants)
                self.assertTrue(np.isfinite(weights["branch"]).all())
                rows = details["history"]
                self.assertEqual([r["step"] for r in rows], [0, 1, 2])
                self.assertEqual(set(rows[0]["losses"]), {"pde", "boundary", "data", "inventory"})
                self.assertIsNone(rows[0]["cosines"]["pde"]["boundary"])
                self.assertTrue(-1 <= rows[-1]["cosines"]["pde"]["boundary"] <= 1)
                self.assertGreater(rows[-1]["norms"]["pde"], 0)
                if first is None:
                    first = rows[0]["losses"]
                self.assertEqual(first, rows[0]["losses"])
                if method == "curriculum":
                    self.assertEqual(rows[0]["weights"]["data"], 0)
                    self.assertEqual(rows[-1]["weights"]["data"], 1)

    def test_isolated_sources_and_invalid_weights(self) -> None:
        empty = np.empty(0)
        physics = replace(self.spec, data_weight=0)
        _, details = fit(physics, self.pool, empty, empty, self.constants)
        self.assertNotIn("data", details["history"][-1]["losses"])
        data = replace(self.spec, pde_weight=0, boundary_weight=0, inventory_weight=0)
        _, details = fit(data, empty, self.x, self.y, self.constants)
        self.assertEqual(set(details["history"][-1]["losses"]), {"data"})
        with self.assertRaises(ValueError):
            replace(data, data_weight=0)
        with self.assertRaises(ValueError):
            replace(physics, method="curriculum")
        with self.assertRaises(ValueError):
            replace(physics, pde_weight=float("nan"))
        with self.assertRaises(ValueError):
            fit(self.spec, self.pool, self.x[:1], self.y, self.constants)

    def test_archive_binding_and_numeric_artifacts(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        np.savez(
            root / "train.npz",
            constants=self.constants,
            initial=12000.0,
            virtual1=self.pool,
            x1=self.x,
            y1=self.y,
        )
        test = dict(id1=self.x, **application_currents())
        for name, x in list(test.items()):
            test[name + "_field"] = 12000 + np.cumsum(x[:, None, :], axis=-1)
        np.savez(root / "test.npz", **test)
        design = {k: digest(root / f"{k}.npz") for k in ("train", "test")}
        (root / "design.json").write_text(json.dumps(design))
        output = root / "trial"
        report = run(root, output, 0.1, [self.spec])
        self.assertEqual(report, json.loads((output / "report.json").read_text()))
        row = report["trials"][0]
        self.assertEqual(row["sha256"], digest(output / row["artifact"]))
        self.assertEqual(set(row["scores"]["groups"]), set(application_currents()))
        with np.load(output / row["artifact"], allow_pickle=False) as artifact:
            self.assertEqual(artifact["branch"].shape, (1, 601, 6))
        with self.assertRaises(FileExistsError):
            run(root, output, 0.1, [self.spec])
        (root / "test.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed test data"):
            run(root, root / "other", 0.1, [self.spec])
