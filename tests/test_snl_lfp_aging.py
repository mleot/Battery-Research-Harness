"""Aging-report contract, digest stop, and committed snapshot checks."""

from __future__ import annotations

import importlib.util
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl

from battery.science.capacity import CapacitySpec
from battery.science.snl_aging import (
    CycleObservation,
    compare_counters,
    cycle_observations,
    endpoint_comparison,
    fitted_capacity_ah,
)
from battery.tools.aging_report import (
    FIGURE_FILES,
    RECORDED_CYCLES_1_3_AH,
    AgingReportError,
    AgingRunReport,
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


class CycleEvidenceTests(unittest.TestCase):
    def test_discharge_runs_reset_each_cycle_and_split_at_rest(self) -> None:
        data = pl.DataFrame(
            {
                "cycle_count": [1, 1, 2, 2, 2, 3],
                "voltage_volt": [3.3, 3.1, 3.0, 3.5, 2.0, 3.2],
                "current_ampere": [-0.55, -0.55, -1.1, -0.001, -1.1, 0.0],
                "discharging_capacity_ah": [0.0, 1.0, 0.2, 0.2, 0.4, 0.0],
            }
        )
        obs = cycle_observations(data, spec=CapacitySpec())
        self.assertEqual(
            obs[1].family(usable=True, mean_discharge_current_a=0.55), "capacity_check"
        )
        self.assertEqual(obs[1].family(usable=True, mean_discharge_current_a=0.8), "aging")
        self.assertEqual(
            obs[2].family(usable=True, mean_discharge_current_a=1.1), "double_discharge"
        )
        self.assertEqual(obs[2].counter_max_ah, 0.4)
        self.assertEqual(endpoint_comparison(obs, [1, 2], cycle=1), (3.1, 2.0))
        with self.assertRaises(ValueError):
            endpoint_comparison(obs, [1, 3], cycle=1)
        with self.assertRaises(ValueError):
            endpoint_comparison(obs, [1, 2], cycle=2)
        self.assertEqual(obs[3].family(usable=False, mean_discharge_current_a=None), "unavailable")
        with self.assertRaises(ValueError):
            obs[3].family(usable=True, mean_discharge_current_a=1.1)

    def test_counter_comparison_keeps_signed_offsets_and_matched_endpoints(self) -> None:
        obs = {1: CycleObservation(1, 1.0), 5: CycleObservation(1, 0.9)}
        check = compare_counters({5: 0.93, 1: 0.99}, obs)
        self.assertAlmostEqual(check.differences_ah[1], -0.01)
        self.assertAlmostEqual(check.differences_ah[5], 0.03)
        self.assertAlmostEqual(check.summary()["median_difference_ah"], 0.01)
        self.assertAlmostEqual(check.counter_retention, 0.9)
        with self.assertRaises(ValueError):
            compare_counters({1: 0.99}, {1: CycleObservation(1, None)})

    @unittest.skipUnless(SCIENCE, "install simulation extra")
    def test_fitted_line_uses_regression_intercept_and_original_cycle_numbers(self) -> None:
        from battery.science.statistics import FadeSpec, capacity_trend

        fit = capacity_trend([1, 2, 5], [1.9, 1.8, 1.5], [1.1] * 3, FadeSpec())
        self.assertAlmostEqual(fit.intercept_ah, 2.0)
        fitted = fitted_capacity_ah(
            [1, 5], intercept_ah=fit.intercept_ah, slope_ah_per_cycle=fit.slope_ah_per_cycle
        )
        self.assertAlmostEqual(fitted[0], 1.9)
        self.assertAlmostEqual(fitted[-1], 1.5)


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
    def test_symlink_output_rejected_before_loading_the_source(self) -> None:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            target.mkdir()
            output = Path(tmp) / "out"
            output.symlink_to(target, target_is_directory=True)
            with patch("battery.tools.aging_report.BatteryArchiveSource") as source:
                with self.assertRaisesRegex(ValueError, "symbolic"):
                    write_aging_report(Path(tmp) / "cache", output)
                source.assert_not_called()
            self.assertFalse(list(target.iterdir()))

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
    def test_rejects_missing_duplicate_and_ambiguous_figure_records(self) -> None:
        source = json.loads((SNAPSHOT / "report.json").read_text())
        figures = source["figures"]
        for bad in (
            figures[:2],
            [figures[0]] * 3,
            [{**figures[0], "produced": False}, *figures[1:]],
        ):
            with self.assertRaises(ValueError):
                AgingRunReport.model_validate({**source, "figures": bad})

    def test_required_files_cannot_be_symlinked_or_missing(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "packet"
            shutil.copytree(SNAPSHOT, root)
            svg = Path(FIGURE_FILES["discharge-capacity"])
            for artifact in (
                "report.json",
                "report.md",
                svg,
                svg.with_suffix(".jpg"),
                svg.with_suffix(".png"),
            ):
                item = root / artifact
                item.unlink()
                with self.assertRaises(ValueError):
                    verify_report_directory(root)
                item.symlink_to(SNAPSHOT / artifact)
                with self.assertRaisesRegex(ValueError, "symbolic"):
                    verify_report_directory(root)
                item.unlink()
                shutil.copyfile(SNAPSHOT / artifact, item)

    def test_snapshot_separates_primary_estimate_and_secondary_diagnostics(self) -> None:
        report = verify_report_directory(SNAPSHOT)
        counter = report.results["counter_comparison"]
        self.assertLess(counter["aging"]["maximum_difference_ah"], 0)
        self.assertGreater(counter["capacity_check"]["minimum_difference_ah"], 0)
        self.assertAlmostEqual(counter["aging"]["counter_retention"], 0.914811, places=6)
        self.assertAlmostEqual(counter["capacity_check"]["counter_retention"], 0.919417, places=6)
        self.assertIn("atypical_discharge_endpoint", {item.code for item in report.diagnostics})
        cycle = next(row for row in report.cycles if row.cycle_index == 2186)
        self.assertEqual(cycle.family, "aging")
        self.assertAlmostEqual(cycle.discharge_capacity_ah, 0.751683, places=6)
        sensitivity = report.results["aging_without_2186"]
        self.assertEqual(sensitivity["cycle_count"], 4476)
        self.assertAlmostEqual(sensitivity["slope_ah_per_cycle"], -1.9285468e-5, places=12)
        self.assertAlmostEqual(sensitivity["residual_rmse_ah"], 0.00198435, places=8)
        self.assertIn("10.1149/1945-7111/abae37", report.provenance["study_credit"])
        self.assertFalse((SNAPSHOT / "counter-differences.csv").exists())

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
        self.assertEqual(report.results["usable_cycle_count"], 4541)
        self.assertEqual(report.results["aging_trend"]["cycle_count"], 4477)
        self.assertEqual(report.results["check_trend"]["cycle_count"], 54)
        self.assertEqual(len(report.results["double_discharge_cycles"]), 10)
        self.assertAlmostEqual(
            report.results["aging_trend"]["retention_fraction"], 0.913479, places=6
        )
        self.assertAlmostEqual(
            report.results["check_trend"]["retention_fraction"], 0.919908, places=6
        )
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
