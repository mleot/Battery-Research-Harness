"""Audit paired comparisons and replay of the frozen illustrated record."""

import gzip
import importlib.util
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from benchmarks.matched_viewer import render, write_snapshot

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence/matched-spme"
ML = all(importlib.util.find_spec(p) for p in ("torch", "pybamm"))
if ML:
    import numpy as np

    from battery.ml.hybrid_study import Trial
    from battery.ml.matched_study import (
        ERRORS,
        control_summary,
        fresh_profiles,
        matched_groups,
        physical_path,
        verify_diagnostics,
    )
    from battery.ml.study_metrics import Drive
    from battery.simulation.spme_operator import cell
    from benchmarks.matched_controls import check_fresh, control_trials
    from benchmarks.matched_inspector import combine


class ViewerTests(unittest.TestCase):
    def test_record_matches_summary_and_template(self) -> None:
        with gzip.open(ROOT / "viewer.json.gz") as stream:
            data = json.load(stream)
        summary = json.loads((ROOT / "report.json").read_text())
        for key in ("controls", "groups", "setup"):
            self.assertEqual(summary[key], data[key])
        self.assertEqual(len(data["runs"]), 144)
        for row, expected in zip(data["runs"], summary["runs"], strict=True):
            self.assertEqual([len(p["voltage_v"]) for p in row.pop("predictions")], [121] * 4)
            self.assertEqual(len(row.pop("history")), 21)
            self.assertEqual(row, expected)
        self.assertNotIn("__MATCHED_JSON__", render(data))

    def test_script_escape_and_nonfinite(self) -> None:
        row = {"text": "</script><script>bad()"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "viewer.json.gz"
            write_snapshot(row, path)
            with gzip.open(path) as source:
                self.assertEqual(json.load(source), row)
        self.assertNotIn(row["text"], render(row))
        with self.assertRaises(ValueError):
            render({"metric": float("nan")})


@unittest.skipUnless(ML, "install ml extras")
class StudyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            dict(
                **asdict(Trial(method=m, seed=i)),
                parameters=42,
                elapsed_s=1,
                labels_seen=8,
                virtual_seen=127,
                metrics=dict.fromkeys(ERRORS, value + offset),
                test_metrics=dict.fromkeys(ERRORS, 3 - offset),
            )
            for m, offset in (("fixed", 1), ("annealing", 0))
            for i, value in enumerate([2, 1, 100])
        ]

    def test_validation_medians_ignore_reversed_test_ranking(self) -> None:
        best, other = matched_groups(self.rows)
        self.assertEqual(best["validation"]["peak_mv"], 2)
        self.assertLess(other["test"]["peak_mv"], best["test"]["peak_mv"])
        self.assertIn("accuracy", best["fronts"])
        self.assertFalse(other["fronts"])
        self.rows[0]["elapsed_s"] = self.rows[1]["elapsed_s"] = 0.1
        self.assertEqual(matched_groups(self.rows)[1]["fronts"], ["accuracy_cost"])

    def test_reject_unpaired(self) -> None:
        for batch in ([], self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                matched_groups(batch)
        for patch in (
            dict(width=24),
            dict(parameters=0),
            dict(parameters=43),
            dict(labels_seen=7),
            dict(virtual_seen=0),
        ):
            with self.assertRaises(ValueError):
                matched_groups([{**self.rows[0], **patch}, *self.rows[1:]])
        with self.assertRaisesRegex(ValueError, "distinct split"):
            combine(
                [{"setup": {"splits": dict.fromkeys(("train", "validation", "test"), "same")}}] * 3
            )

    def test_check_diagnostic_semantics(self) -> None:
        spec = Trial(steps=1, flux=0.1, voltage_slope=0.1)
        weights = spec.weights()
        matrix = {k: dict.fromkeys(weights, 1.0) for k in weights}
        row = dict(step=0, losses=weights, weights=weights, norms=weights, cosines=matrix)
        verify_diagnostics([row], spec)
        for x in (2, -0.5):
            matrix["salt"]["pde"] = x
            with self.assertRaises(ValueError):
                verify_diagnostics([row], spec)
        matrix["salt"]["pde"] = 1
        with self.assertRaises(ValueError):
            verify_diagnostics([{**row, "norms": {**weights, "salt": -1}}], spec)

    def test_reconstruct_baseline(self) -> None:
        profiles = fresh_profiles()
        self.assertEqual(len({x.tobytes() for x, _, _ in profiles}), 24)
        self.assertEqual(
            {(soc, temp) for _, soc, temp in profiles}, {(0.5, 20), (0.5, 30), (0.6, 20), (0.6, 30)}
        )
        current, soc, temp = profiles[0]
        d = Drive.prepare(cell(soc, temp), current)
        path = physical_path(d)
        np.testing.assert_allclose(
            path["baseline_voltage_v"], d.cell.voltage(d.solid, 1 + d.z, current)
        )
        np.testing.assert_allclose(path["baseline_salt_mol_m3"], 1000 * (1 + d.z[:, 0]))
        for key, col in (("neg_surface_stoich", 5), ("pos_surface_stoich", 11)):
            np.testing.assert_array_equal(path[key], d.solid[:, col])

    def test_overlap_rejected_before_training(self) -> None:
        currents = np.stack([x for x, _, _ in fresh_profiles()])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.npz"
            np.savez(path, current=currents[3:4])
            with self.assertRaisesRegex(ValueError, "overlaps reference"):
                check_fresh(Path(tmp), currents)
            from battery.ml.spme_design import inputs

            np.savez(path, current=-currents, virtual_z=inputs(currents[:1])["z"])
            with self.assertRaisesRegex(ValueError, "overlaps virtual"):
                check_fresh(Path(tmp), currents)

    def test_controls_keep_disjoint_sources(self) -> None:
        physics, data, fixed, adaptive = control_trials(113)
        self.assertEqual(set(physics.weights()), {"pde"})
        self.assertNotIn("pde", data.weights())
        self.assertEqual(fixed.weights(), adaptive.weights())
        record = json.loads((ROOT / "controls.json").read_text())
        rows = record["runs"]
        self.assertEqual(control_summary(rows), record["summary"])
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                control_summary(invalid)
