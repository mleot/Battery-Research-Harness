"""Verify offline replay, normalization, mixed controls and tamper checks."""

import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

ML = all(importlib.util.find_spec(p) is not None for p in ("torch", "pybamm"))
if ML:
    import numpy as np

    from battery.ml.particle import application_currents
    from battery.ml.particle_adaptive import Trial
    from benchmarks.particle_adaptive import run
    from benchmarks.particle_report import combine, evaluate, render
    from benchmarks.state_fit import digest


@unittest.skipUnless(ML, "install ml extra")
class ParticleReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.data / "models"
        currents = application_currents()
        np.savez(
            self.data / "train.npz",
            initial=13000.0,
            constants=[0.5, 0.6],
            x1=currents["pulse"][:2],
            virtual1=currents["cc"],
            y1=np.ones((2, 21, 601)),
        )
        test = dict(id1=currents["cc"][:1], **currents)
        for key, x in list(test.items()):
            test[key + "_field"] = 13000 + np.cumsum(x[:, None], axis=-1)
        np.savez(self.data / "test.npz", **test)
        design = {k: digest(self.data / f"{k}.npz") for k in ("train", "test")}
        (self.data / "design.json").write_text(json.dumps(design))
        spec = Trial(steps=2, labels=2, width=4, points=8)
        self.report = run(
            self.data,
            self.root,
            0.1,
            [
                replace(spec, data_weight=0),
                replace(spec, pde_weight=0, boundary_weight=0, width=6, labels=1),
                spec,
            ],
        )

    def test_mixed_controls_normalize_by_reference_range_and_render_offline(self) -> None:
        record = evaluate(self.root, self.data)
        self.assertEqual(len(record["profiles"]), 17)
        ref = np.asarray(record["profiles"][0]["reference"])
        for trial in record["trials"]:
            self.assertEqual(len(trial["traces"]), len(record["profiles"]))
            trace = trial["traces"][0]
            expected = np.abs(trace["prediction"] - ref).mean() / np.ptp(ref) * 100
            self.assertAlmostEqual(trace["error"], expected, places=5)
        record["device"] = "</script><script>alert(1)</script>"
        html = render(record)
        self.assertIn("Research sources across trials", html)
        self.assertIn("10.1007/s13218-026-00943-x", html)
        self.assertNotIn(record["device"], html)
        self.assertNotIn("__PARTICLE_JSON__", html)
        self.assertNotIn("<script src=", html)
        self.assertIn('id="cosine"', html)

    def test_matched_seed_distributions(self) -> None:
        records = []
        for seed, error in ((41, 3), (42, 1), (43, 2)):
            row = json.loads(json.dumps(self.report))
            for trial in row["trials"]:
                trial["spec"]["seed"] = seed
                trial["scores"].update(application=error, validation=error * 2)
            records.append(row)
        result = combine(records)
        self.assertEqual(len(result["trials"]), 9)
        self.assertEqual(result["groups"][0]["application"], dict(low=1, median=2, high=3))
        self.assertEqual(result["groups"][0]["validation"]["median"], 4)
        with self.assertRaisesRegex(ValueError, "distinct"):
            combine(records + records[:1])
        records[1]["trials"][0]["spec"]["width"] += 1
        with self.assertRaisesRegex(ValueError, "matched"):
            combine(records)

    def test_mismatched_scores_weights_and_holdout_are_rejected(self) -> None:
        path = self.root / "report.json"
        first = self.report["trials"][0]
        first["scores"]["validation"] += 5
        path.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "scores disagree"):
            evaluate(self.root, self.data)
        (self.root / first["artifact"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed operator"):
            evaluate(self.root, self.data)
        (self.data / "test.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed test archive"):
            evaluate(self.root, self.data)
