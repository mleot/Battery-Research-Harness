"""Snapshot checks for the LG M50 transfer report. No solver or download."""

import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "docs" / "evidence" / "lg-m50-transfer"
SKILL = ROOT / "skills" / "lg-m50-transfer-report" / "SKILL.md"
CALIBRATION = json.loads((ROOT / "docs/evidence/measured-calibration.json").read_text())
DYNAMICS = json.loads((ROOT / "docs/evidence/measured-dynamics.json").read_text())


class TransferSnapshotTests(unittest.TestCase):
    def test_committed_snapshot_has_measured_overlays_and_recorded_scores(self) -> None:
        report = json.loads((SNAPSHOT / "report.json").read_text(encoding="utf-8"))
        markdown = (SNAPSHOT / "report.md").read_text(encoding="utf-8")
        self.assertEqual(report["schema_version"], "lg-m50-transfer-report.v1")
        self.assertTrue(report["results"]["measured_voltage"])
        self.assertIn("What ran", markdown)
        self.assertIn("rested voltage", markdown)
        self.assertIn(
            "Measured discharge voltages are used only for scoring and plotting", markdown
        )
        self.assertIn(report["provenance"]["data_credit"], markdown)
        self.assertIn("https://creativecommons.org/licenses/by/4.0/", markdown)
        figures = report["figures"]
        self.assertEqual(len(figures), 32)
        self.assertTrue(all(figure["produced"] for figure in figures))
        for figure in figures:
            path = SNAPSHOT / figure["filename"]
            self.assertTrue(path.is_file(), figure["filename"])
            svg = path.read_text(encoding="utf-8")
            self.assertIn("<svg", svg)
            self.assertNotIn('class="title"', svg)
            self.assertIn(figure["filename"], markdown)
            self.assertIn(figure["x_unit"], figure["caption"])
            self.assertIn(figure["y_unit"], figure["caption"])
            if "voltage" in figure["figure_id"]:
                self.assertIn("Measured", svg)
                self.assertIn("Voltage [V]", svg)
                self.assertIn("Calibrated SPMe", svg)
                self.assertIn('stroke-dasharray="8 4"', svg)
        recorded_cal = {
            (row["cell"], row["step"]): row["full"]
            for row in CALIBRATION["rows"]
            if row["cell"] in {"03", "04"} and row["step"] in {7, 12}
        }
        for row in report["results"]["calibration_rows"]:
            expected = recorded_cal[(row["cell"], row["step"])]
            self.assertEqual(row["calibrated"]["count"], expected["count"])
            self.assertAlmostEqual(row["calibrated"]["rmse_mv"], expected["rmse_mv"], places=5)
        recorded_dyn = {(row["cell"], row["step"]): row for row in DYNAMICS["held_out"]}
        for row in report["results"]["dynamics_rows"]:
            expected = recorded_dyn[(row["cell"], row["step"])]
            self.assertAlmostEqual(
                row["dynamic"]["rmse_mv"], expected["dynamic"]["rmse_mv"], places=5
            )
            self.assertAlmostEqual(row["prior"]["rmse_mv"], expected["prior"]["rmse_mv"], places=5)
        measured = report["trajectories"]["c03-s07"]["calibration"]["measured_v"]
        self.assertGreater(len(measured), 2)
        self.assertGreater(measured[0], 3.9)
        self.assertLess(measured[-1], measured[0])

    def test_every_plotted_voltage_series_reproduces_its_scores(self) -> None:
        report = json.loads((SNAPSHOT / "report.json").read_text(encoding="utf-8"))
        for window, models in (
            ("calibration", ("calibrated", "nominal")),
            ("dynamics", ("dynamic", "prior", "spme")),
        ):
            rows = report["results"][f"{window}_rows"]
            self.assertEqual(len(rows), 4)
            for row in rows:
                key = f"c{row['cell']}-s{row['step']:02d}"
                samples = report["trajectories"][key][window]
                for model in models:
                    with self.subTest(window=window, key=key, model=model):
                        scores = row[model]
                        errors = [
                            1000 * (v - reference)
                            for v, reference in zip(
                                samples[f"{model}_v"], samples["measured_v"], strict=True
                            )
                        ]
                        self.assertEqual(len(samples["time_s"]), len(errors))
                        self.assertEqual(scores["count"], len(errors))
                        self.assertAlmostEqual(scores["bias_mv"], sum(errors) / len(errors))
                        self.assertAlmostEqual(scores["max_absolute_mv"], max(map(abs, errors)))
                        self.assertAlmostEqual(
                            scores["rmse_mv"], math.sqrt(sum(v * v for v in errors) / len(errors))
                        )

    def test_skill_requires_produced_figures_and_measured_traces(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        self.assertIn("produced", text)
        self.assertIn("report.json", text)
        self.assertIn("measured_voltage", text)
        self.assertIn("Do not invent", text)
        self.assertIn("synthetic", text)
