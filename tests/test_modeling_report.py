"""Live SPMe prediction report generation against the packaged recipe."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    from battery.tools.run_report import (
        FIGURE_FILES,
        MissingFigureError,
        build_prediction_report,
        require_produced_figures,
        verify_report_directory,
        voltage_comparison,
    )


@unittest.skipUnless(SIM, "install simulation extra")
class PredictionReportRunTests(unittest.TestCase):
    def test_live_report_produces_journal_figures_and_refuses_missing_claims(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "report"
            report = build_prediction_report(output, code_revision="fixture")
            verified = verify_report_directory(output)
            self.assertEqual(verified.run_id, report.run_id)
            self.assertEqual(report.code_revision, "fixture")
            self.assertEqual(report.method_settings["primary_mode"], "spme")
            self.assertEqual(report.results["spme_used"], "spme")
            self.assertEqual(report.results["dfn_used"], "dfn")
            self.assertEqual(report.fallbacks, ())
            produced = tuple(figure.figure_id for figure in report.figures if figure.produced)
            self.assertEqual(produced, tuple(FIGURE_FILES))
            require_produced_figures(report, produced)
            with self.assertRaises(MissingFigureError):
                require_produced_figures(report, ("measured-voltage-overlay",))
            scores = voltage_comparison(
                report.trajectories["spme_voltage_v"],
                report.trajectories["dfn_voltage_v"],
            )
            self.assertAlmostEqual(scores.rmse_mv, report.results["rmse_mv"], places=12)
            self.assertGreater(report.results["rmse_mv"], 0.0)
            with self.assertRaises(ValueError):
                build_prediction_report(output, code_revision="fixture")
