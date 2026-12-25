"""Aging-report contract, digest stop, and committed snapshot checks."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from battery.tools.aging_report import (
    FIGURE_FILES,
    RECORDED_CYCLES_1_3_AH,
    AgingReportError,
    archive_png_name,
    inspection_preview_name,
    render_capacity_trend,
    render_discharge_capacity,
    verify_report_directory,
    write_aging_report,
)

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "docs" / "evidence" / "snl-lfp-aging"
SCIENCE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
PREVIEWS = importlib.util.find_spec("PIL") is not None


class AgingFigureTests(unittest.TestCase):
    def test_capacity_figures_use_compact_axes_without_titles(self) -> None:
        svg = render_discharge_capacity((5, 6, 7), (1.01, 1.00, 0.99), (1, 2), (1.03, 1.03), (), ())
        self.assertIn("<svg", svg)
        self.assertIn("Cycle index", svg)
        self.assertIn("Discharge capacity [Ah]", svg)
        self.assertIn('width="520"', svg)
        self.assertNotIn('class="title"', svg)
        trend = render_capacity_trend(
            (5, 6, 7),
            (1.01, 1.00, 0.99),
            slope_ah_per_cycle=-0.01,
            intercept_ah=1.06,
            color="#000000",
            label="1C aging capacity_trend",
        )
        self.assertIn("capacity_trend", trend)
        self.assertNotIn('class="title"', trend)


class AgingDigestTests(unittest.TestCase):
    def test_digest_mismatch_stops_the_report(self) -> None:
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            output = Path(tmp) / "out"
            with patch("battery.data.adapters.battery_archive.urlopen") as fetch:
                fetch.return_value.__enter__.return_value.read.side_effect = [b"not-the-pin", b""]
                with self.assertRaises(AgingReportError):
                    write_aging_report(cache, output)
            self.assertFalse(output.exists())

    def test_missing_download_stops_the_report(self) -> None:
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            output = Path(tmp) / "out"
            with patch(
                "battery.data.adapters.battery_archive.urlopen",
                side_effect=OSError("offline"),
            ):
                with self.assertRaises(AgingReportError):
                    write_aging_report(cache, output)
            self.assertFalse(output.exists())


@unittest.skipUnless(SNAPSHOT.is_dir(), "aging snapshot is not committed yet")
class AgingSnapshotTests(unittest.TestCase):
    def test_committed_snapshot_satisfies_the_report_contract(self) -> None:
        report = verify_report_directory(SNAPSHOT)
        payload = json.loads((SNAPSHOT / "report.json").read_text(encoding="utf-8"))
        markdown = (SNAPSHOT / "report.md").read_text(encoding="utf-8")
        self.assertEqual(report.schema_version, "snl-lfp-aging-report.v1")
        self.assertEqual(
            [round(value, 6) for value in report.results["cycles_1_3_discharge_ah"]],
            list(RECORDED_CYCLES_1_3_AH),
        )
        self.assertTrue(report.results["cycles_1_3_match_recorded"])
        self.assertGreater(report.results["usable_cycle_count"], 3)
        self.assertIsNotNone(report.results["aging_trend"]["slope_ah_per_cycle"])
        self.assertIsNotNone(report.results["check_trend"]["slope_ah_per_cycle"])
        produced = [figure.figure_id for figure in report.figures if figure.produced]
        self.assertEqual(produced, list(FIGURE_FILES))
        for figure in report.figures:
            preview = inspection_preview_name(figure)
            self.assertTrue((SNAPSHOT / figure.filename).is_file())
            self.assertTrue((SNAPSHOT / preview).is_file())
            self.assertTrue((SNAPSHOT / archive_png_name(figure)).is_file())
            self.assertIn(preview, markdown)
            checklist = (SNAPSHOT / "README.md").read_text(encoding="utf-8")
            self.assertIn("## Short review", checklist)
            self.assertIn(preview, checklist)
            svg = (SNAPSHOT / figure.filename).read_text(encoding="utf-8")
            self.assertNotIn('class="title"', svg)
            self.assertIn("Discharge capacity [Ah]", svg)
        self.assertEqual(payload["inputs"]["row_count"], 465885)
        self.assertIn("What ran", markdown)


@unittest.skipUnless(SCIENCE and PREVIEWS, "install simulation extra, Pillow, and rsvg-convert")
class AgingGenerationTests(unittest.TestCase):
    def test_empty_output_is_required(self) -> None:
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            output.mkdir()
            (output / "keep.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not empty"):
                write_aging_report(Path(tmp) / "cache", output)
            self.assertEqual((output / "keep.txt").read_text(encoding="utf-8"), "keep")
