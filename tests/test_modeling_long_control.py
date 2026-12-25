"""Fresh PyBaMM holdout replay for the checked-in 100k physics-only control."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from benchmarks.long_control import FROZEN, replay
    from benchmarks.particle_report import score_profiles


@unittest.skipUnless(SIM, "install simulation extra")
class LongControlTests(unittest.TestCase):
    def test_profiles_cannot_silently_shift_against_predictions(self) -> None:
        profiles = [{"group": k} for k in ("cc", "id0", "cc")]
        with self.assertRaisesRegex(ValueError, "group order"):
            score_profiles(FROZEN, {}, profiles, 1.0, ("cc", "id0"))

    def test_new_references_match_frozen_holdouts(self) -> None:
        report = replay()
        (trial,) = report["trials"]
        self.assertEqual(len(report["profiles"]), 32)
        self.assertEqual([len(t["prediction"]) for t in trial["traces"]], [601] * 32)
        self.assertEqual([p["group"] for p in report["profiles"][-16:]], ["id0"] * 16)
        errors = np.array([t["error"] for t in trial["traces"]])
        self.assertTrue(np.isfinite(errors).all())
        np.testing.assert_allclose(
            [errors[:16].mean(), errors[16:].mean()],
            [trial["scores"]["application"], trial["scores"]["validation"]],
            rtol=1e-5,
            atol=1e-7,
        )

    def test_changed_artifact_or_incomplete_run_refused(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("benchmarks.long_control.reference_field") as solve,
        ):
            root = Path(tmp)
            report = json.loads((FROZEN / "report.json").read_text())
            (root / "report.json").write_text(json.dumps(report))
            (root / "operator-000.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "operator"):
                replay(root)
            trial = report["trials"][0]
            for obj, key, value in [
                (trial["active_weights"], "data", 1),
                (trial["history"][0]["weights"], "boundary", 0.5),
                (trial["history"][1], "step", 1234),
                (trial["history"][-1]["cosines"]["pde"], "data", None),
            ]:
                with self.subTest(key=key):
                    original = obj.copy()
                    obj[key] = value
                    (root / "report.json").write_text(json.dumps(report))
                    with self.assertRaisesRegex(ValueError, "objectives"):
                        replay(root)
                    obj.clear()
                    obj.update(original)
            report["progress"]["completed_steps"] = 65000
            (root / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "completed"):
                replay(root)
            solve.assert_not_called()
