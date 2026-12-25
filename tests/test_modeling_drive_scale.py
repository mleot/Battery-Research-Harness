"""Measured drive transfer invariants and an independent check on the published scores."""

import importlib.util
import json
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from unittest.mock import patch

ML = all(importlib.util.find_spec(p) for p in ("torch", "pybamm"))
if ML:
    import numpy as np

    from battery.domain.protocol import ProtocolProgram
    from battery.ml import drive_scale as study
    from battery.ml.drive_cycles import DriveMeasurement, DriveStart
    from battery.ml.replay import VoltageSamples

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence"


@unittest.skipUnless(ML, "install ml extra")
class DriveScaleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.t = np.arange(3001) / 10
        self.training = tuple(self.sample(i) for i in range(4))
        self.holdout = self.sample(4)
        self.recipe = study.Recipe(updates=3, samples_per_drive=4)

    def sample(self, index: int) -> "DriveMeasurement":
        current = -np.minimum(self.t * 100, index + 1)
        drive = DriveStart(
            cell="NMC063" if index < 4 else "NMC068",
            family="LG_M50LT",
            ambient_c=25,
            preceding_rest_s=7200,
            source_sha256=f"{index:064x}",
            program=ProtocolProgram(
                protocol_id=f"profile-{index}", revision=1, time_s=self.t, current_a=current
            ),
        )
        return DriveMeasurement(
            drive=drive, observed=VoltageSamples(time_s=self.t, voltage_v=4.1 + 0.002 * current)
        )

    def physical(self, drive: "DriveStart") -> "study.Physics":
        x = np.repeat(np.asarray(drive.program.current_a)[:, None], 8, axis=1)
        return study.Physics(drive, np.full(len(x), 4.1), x, x[:, :6].copy())

    def test_physical_lag_never_uses_a_future_sample(self) -> None:
        p = self.physical(self.holdout.drive)
        future = replace(
            p, current_features=p.current_features.copy(), concentrations=p.concentrations.copy()
        )
        future.current_features[20:] += 5
        future.concentrations[20:] += 7
        for arch in study.GRID:
            np.testing.assert_array_equal(
                study.design(p, arch)[:20], study.design(future, arch)[:20]
            )
        changed = replace(p, concentrations=p.concentrations + 7)
        np.testing.assert_array_equal(
            study.design(p, study.GRID[-1]), study.design(changed, study.GRID[-1])
        )
        self.assertFalse(
            np.array_equal(study.design(p, study.GRID[0]), study.design(changed, study.GRID[0]))
        )

    def test_frozen_repeatable_fit_matched_batches_and_guard(self) -> None:
        with patch.object(study, "simulate", side_effect=self.physical):
            data = study.prepare(self.training)
        small = study.fit(data, study.GRID[0], 17, self.recipe)
        repeat = study.fit(data, study.GRID[0], 17, self.recipe)
        self.assertEqual(small.record(), repeat.record())
        wide = study.fit(data, study.GRID[-1], 17, self.recipe)
        self.assertEqual(small.batch_sha256, wide.batch_sha256)
        self.assertGreater(wide.record()["parameters"], small.record()["parameters"])
        self.assertFalse(any(p.requires_grad for p in small.model.parameters()))
        p = self.physical(self.holdout.drive)
        np.testing.assert_array_equal(small.predict(p), p.voltage_v)
        self.assertFalse(np.array_equal(small.predict(p, diagnostic=True), p.voltage_v))
        for update in (
            {"cell": "NMC063"},
            {"source_sha256": small.sources[0]},
            {"program": self.training[0].drive.program},
        ):
            with self.assertRaisesRegex(ValueError, "reused"):
                small.predict(replace(p, drive=p.drive.model_copy(update=update)), diagnostic=True)

    def test_bad_split_or_duplicate_seeds_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "NMC063"):
            study.prepare((*self.training[:3], self.holdout))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.prepare((*self.training[:3], self.training[0]))
        with self.assertRaisesRegex(ValueError, "distinct"):
            study.Recipe(seeds=(7, 7))
        for seed in (17 + 2**32, -1, 0.5, True):
            with self.assertRaises(ValueError):
                study.Recipe(seeds=(17, seed))
        with patch.object(study, "simulate", side_effect=self.physical):
            data = study.prepare(self.training)
        with self.assertRaisesRegex(ValueError, "NMC063"):
            replace(data, physical=(*data.physical[:3], self.physical(self.holdout.drive)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replace(data, physical=(*data.physical[:3], data.physical[0]))
        with self.assertRaisesRegex(ValueError, "residuals"):
            replace(data, residual_mv=data.residual_mv[:2])


class SnapshotTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("PIL"), "install Pillow")
    def test_custom_schedule_cannot_produce_labeled_study_plots(self) -> None:
        from benchmarks.drive_scale_figures import render

        report = json.loads((EVIDENCE / "drive-scale/report.json").read_text())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report["recipe"]["updates"] = 700
            (root / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "registered"):
                render(root)
            self.assertEqual([p.name for p in root.iterdir()], ["report.json"])

    def test_controls_and_source_match_prior_study_and_paired_scores(self) -> None:
        report = json.loads((EVIDENCE / "drive-scale/report.json").read_text())
        baseline = json.loads((EVIDENCE / "drive-cycles.json").read_text())
        for role, filename in (
            ("scientific", "battery/ml/drive_scale.py"),
            ("runner", "benchmarks/drive_scale.py"),
        ):
            path = EVIDENCE.parents[1] / filename
            self.assertEqual(report["code_sha256"][role], sha256(path.read_bytes()).hexdigest())
        runs = report["training"]["trials"]
        profiles = report["held_out"]
        self.assertTrue(report["previously_inspected"])
        self.assertEqual(len(profiles), 8)
        for prior, row in zip(baseline["held_out"], profiles, strict=True):
            for key in ("profile", "cell", "above_training_peak", "source_sha256"):
                self.assertEqual(row[key], prior[key])
            for control in ("spme", "static", "dynamic"):
                self.assertAlmostEqual(
                    row["controls"][control]["rmse_mv"], prior[control]["rmse_mv"], delta=0.01
                )
        for seed in report["recipe"]["seeds"]:
            paired = [run for run in runs if run["seed"] == seed]
            self.assertEqual(len(paired), 5)
            self.assertEqual(len({x["batch_sha256"] for x in paired}), 1)
        for model, summary in report["summary"]["models"].items():
            values = []
            for trial in summary["trials"]:
                scores = [row["scores"][model][str(trial["seed"])]["rmse_mv"] for row in profiles]
                values.append(mean(scores))
                self.assertAlmostEqual(trial["mean_rmse_mv"], values[-1])
                guarded = [
                    row["controls"]["spme"]["rmse_mv"] if row["above_training_peak"] else score
                    for row, score in zip(profiles, scores, strict=True)
                ]
                self.assertAlmostEqual(trial["guarded_mean_rmse_mv"], mean(guarded))
            self.assertAlmostEqual(summary["median_mv"], median(values))
            self.assertFalse(summary["all_pass"])
        summaries = report["summary"]["models"]
        self.assertEqual(len(report["summary"]["paired"]), 3)
        for pair in report["summary"]["paired"]:
            candidate = summaries[pair["candidate"]]["trials"]
            reference = summaries[pair["reference"]]["trials"]
            deltas = [
                a["mean_rmse_mv"] - b["mean_rmse_mv"]
                for a, b in zip(candidate, reference, strict=True)
            ]
            self.assertEqual(deltas, pair["difference_mv"])
            self.assertEqual(sum(v < 0 for v in deltas), pair["lower_rmse_count"])
            self.assertAlmostEqual(median(deltas), pair["median_difference_mv"])
