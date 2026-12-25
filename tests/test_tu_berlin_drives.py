"""Committed TU Berlin drive snapshot checks that do not require a live solver."""

import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "docs" / "evidence" / "tu-berlin-drives"
EVIDENCE = ROOT / "docs" / "evidence" / "drive-cycles.json"
HELD_OUT = (
    ("NMC068", "4_CSHVC"),
    ("NMC068", "5_FTP-72"),
    ("NMC068", "6_FTP-75"),
    ("NMC068", "7_HWFET"),
    ("NMC069", "9_US06"),
    ("NMC069", "10_PDTCB"),
    ("NMC069", "11_PDMHC"),
    ("NMC069", "12_OCTBC"),
)


class DriveSnapshotTests(unittest.TestCase):
    def test_snapshot_figures_and_recorded_scores(self) -> None:
        report = json.loads((SNAPSHOT / "report.json").read_text())
        evidence = json.loads(EVIDENCE.read_text())
        markdown = (SNAPSHOT / "report.md").read_text()
        for text in [report["inputs"]["attribution"], markdown]:
            self.assertIn("Jiaqi Yao", text)
            self.assertIn("https://doi.org/10.14279/depositonce-21133", text)
            self.assertIn("https://creativecommons.org/licenses/by/4.0/", text)
        self.assertEqual(report["schema_version"], "tu-berlin-drive-report.v1")
        self.assertEqual(len(report["figures"]), 24)
        self.assertEqual(
            [(row["cell"], row["profile"]) for row in report["results"]["held_out"]],
            list(HELD_OUT),
        )
        self.assertFalse(report["results"]["passes_all_profiles"])
        self.assertEqual(report["results"]["pass_count"], 4)
        for figure in report["figures"]:
            path = SNAPSHOT / figure["filename"]
            self.assertTrue(figure["produced"])
            self.assertTrue(path.is_file(), figure["filename"])
            svg = path.read_text()
            self.assertNotIn('class="title"', svg)
            self.assertIn("Jiaqi Yao", svg)
            self.assertIn("https://creativecommons.org/licenses/by/4.0/", svg)
            self.assertIn("Time [s]", svg)
            self.assertIn(figure["filename"], markdown)
            self.assertIn(figure["caption"], markdown)
        for recorded, plotted in zip(
            evidence["held_out"], report["results"]["held_out"], strict=True
        ):
            key = recorded["cell"].lower() + "-" + recorded["profile"].split("_", 1)[1].lower()
            trace = report["trajectories"][key]
            self.assertEqual({len(series) for series in trace.values()}, {3300})
            self.assertEqual(-min(trace["current_a"]), recorded["peak_a"])
            for mode in ("spme", "dynamic"):
                residuals = [
                    1000 * (pred - obs)
                    for pred, obs in zip(trace[mode + "_v"], trace["measured_v"], strict=True)
                ]
                expected = recorded[mode]
                rmse = math.sqrt(math.fsum(v * v for v in residuals) / len(residuals))
                self.assertAlmostEqual(rmse, expected["rmse_mv"], delta=1e-5)
                self.assertAlmostEqual(
                    math.fsum(residuals) / len(residuals), expected["bias_mv"], delta=1e-5
                )
                self.assertAlmostEqual(
                    max(map(abs, residuals)), expected["max_absolute_mv"], delta=1e-5
                )
            self.assertEqual(plotted["spme_rmse_mv"], round(recorded["spme"]["rmse_mv"], 4))
            self.assertEqual(plotted["dynamic_rmse_mv"], round(recorded["dynamic"]["rmse_mv"], 4))
            self.assertEqual(plotted["passes"], recorded["passes"])
            self.assertEqual(plotted["source_sha256"], recorded["source_sha256"])
        voltage = (SNAPSHOT / "fig02-voltage-nmc068-cshvc.svg").read_text()
        self.assertIn('stroke-dasharray="8 4"', voltage)
        self.assertIn('stroke-dasharray="2 3"', voltage)
        self.assertIn("Voltage [V]", voltage)
        residual = (SNAPSHOT / "fig03-residual-nmc068-cshvc.svg").read_text()
        self.assertIn("Residual [mV]", residual)
        current = (SNAPSHOT / "fig01-current-nmc068-cshvc.svg").read_text()
        self.assertIn("Current [A]", current)
