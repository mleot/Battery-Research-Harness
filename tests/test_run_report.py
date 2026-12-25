"""Report contract checks that do not require a live solver."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from battery.tools.run_report import (
    FIGURE_FILES,
    REQUIRED_REPORT_FIELDS,
    MissingFigureError,
    PredictionRunReport,
    load_report,
    render_protocol_current,
    require_produced_figures,
    verify_report_directory,
    voltage_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "docs" / "evidence" / "spme-chen2020-prediction"
SKILL = ROOT / "skills" / "prediction-run-report" / "SKILL.md"


def _minimal_report(*, produced: bool) -> PredictionRunReport:
    figure = {
        "figure_id": "voltage-overlay",
        "filename": FIGURE_FILES["voltage-overlay"],
        "title": "Terminal voltage overlay",
        "caption": "Figure 2. Voltage in V versus time in s.",
        "x_unit": "s",
        "y_unit": "V",
        "applicability": "Synthetic Chen2020.",
        "produced": produced,
        "exclusion_reason": None if produced else "Trajectory unavailable.",
    }
    return PredictionRunReport.model_validate(
        {
            "schema_version": "prediction-run-report.v1",
            "run_id": "fixture",
            "title": "Fixture report",
            "what_ran": [{"order": 1, "name": "Predict", "detail": "Called predict_cell."}],
            "inputs": {},
            "method_settings": {"primary_mode": "spme"},
            "recipe_identity": {
                "protocol_id": "prediction",
                "revision": 1,
                "source": "examples/prediction.json",
                "sample_count": 2,
                "duration_s": 15.0,
            },
            "code_revision": "fixture",
            "diagnostics": [],
            "fallbacks": [],
            "results": {"rmse_mv": 0.1},
            "figures": [figure],
            "applicability": ["Synthetic recipe."],
            "exclusions": ["No measured voltage."],
            "provenance": {},
            "trajectories": {},
        }
    )


class RunReportContractTests(unittest.TestCase):
    def test_voltage_comparison_uses_millivolt_residuals(self) -> None:
        scores = voltage_comparison((3.6, 3.5), (3.599, 3.502))
        self.assertEqual(scores.count, 2)
        self.assertAlmostEqual(scores.bias_mv, -0.5, places=9)
        self.assertAlmostEqual(scores.max_absolute_mv, 2.0, places=9)

    def test_require_produced_figures_refuses_missing_claims(self) -> None:
        report = _minimal_report(produced=True)
        require_produced_figures(report, ("voltage-overlay",))
        with self.assertRaises(MissingFigureError):
            require_produced_figures(report, ("voltage-overlay", "concentration-end-discharge"))
        omitted = _minimal_report(produced=False)
        with self.assertRaises(MissingFigureError):
            require_produced_figures(omitted, ("voltage-overlay",))

    def test_skill_requires_produced_figures_and_forbids_invented_numbers(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        self.assertIn("produced", text)
        self.assertIn("report.json", text)
        self.assertIn("not produced", text)
        self.assertIn("Do not invent", text)

    def test_protocol_svg_records_units(self) -> None:
        svg = render_protocol_current((0.0, 15.0, 30.0), (0.0, -1.0, 0.0))
        self.assertIn("<svg", svg)
        self.assertIn("Time (s)", svg)
        self.assertIn("Current (A, charging-positive)", svg)

    def test_committed_snapshot_satisfies_the_report_contract(self) -> None:
        report = verify_report_directory(SNAPSHOT)
        payload = json.loads((SNAPSHOT / "report.json").read_text(encoding="utf-8"))
        for field in REQUIRED_REPORT_FIELDS:
            self.assertIn(field, payload)
        self.assertEqual(report.schema_version, "prediction-run-report.v1")
        self.assertTrue(report.recipe_identity.synthetic)
        self.assertIsNone(report.recipe_identity.catalog_dataset)
        produced = [figure.figure_id for figure in report.figures if figure.produced]
        self.assertEqual(produced, list(FIGURE_FILES))
        require_produced_figures(report, produced)
        with self.assertRaises(MissingFigureError):
            require_produced_figures(report, [*produced, "measured-voltage-overlay"])
        markdown = (SNAPSHOT / "report.md").read_text(encoding="utf-8")
        self.assertIn("What ran", markdown)
        for figure in report.figures:
            self.assertIn(figure.filename, markdown)
            self.assertIn(figure.x_unit, figure.caption)
            self.assertIn(figure.y_unit, figure.caption)

    def test_verify_rejects_a_claimed_file_that_is_absent(self) -> None:
        report = load_report(SNAPSHOT / "report.json")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "report.json").write_text(
                (SNAPSHOT / "report.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (root / "report.md").write_text("placeholder\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_report_directory(root)
        self.assertTrue(report.figures[0].produced)
