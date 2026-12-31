"""Live SPMe prediction report generation against the packaged recipe."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    from battery.ml.adaptive import Prediction, PredictionSpec
    from battery.ml.replay import VoltageSamples, score_voltage
    from battery.simulation.models import ModelSpec, build_model
    from battery.tools.run_report import (
        CHEN2020_LN_UM,
        CHEN2020_LP_UM,
        CHEN2020_LS_UM,
        CONCENTRATION_FIELDS,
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
            self.assertEqual([c.paper_id for c in verified.citations], ["chen"])
            self.assertIn(verified.citations[0].url, (output / "report.md").read_text())
            self.assertEqual(verified.run_id, report.run_id)
            self.assertEqual(report.code_revision, "fixture")
            self.assertEqual(report.method_settings["primary_mode"], "spme")
            self.assertEqual(report.results["spme_used"], "spme")
            self.assertEqual(report.results["dfn_used"], "dfn")
            self.assertEqual(report.fallbacks, ())
            self.assertEqual(report.results["last_full_load_time_s"], 900)
            self.assertEqual(report.results["end_discharge_time_s"], 915)
            self.assertIn("915 s", report.figures[4].caption)
            self.assertIn("900 s", report.figures[4].caption)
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

    def test_failed_solver_writes_an_honest_partial_report(self) -> None:
        for failed in ({"spme"}, {"dfn"}, {"spme", "dfn"}):

            def solve(
                spec: PredictionSpec,
                members: tuple,
                calibration: object,
                *,
                failed: set[str] = failed,
            ) -> Prediction:
                if spec.mode in failed:
                    raise ValueError("unavailable fixture")
                return Prediction(
                    requested=spec.mode,
                    used=spec.mode,
                    time_s=spec.time_s,
                    voltage_v=(3.6,) * len(spec.time_s),
                )

            with (
                self.subTest(failed=failed),
                TemporaryDirectory() as temp,
                patch("battery.tools.cell.predict", side_effect=solve),
            ):
                root = Path(temp)
                build_prediction_report(root, code_revision="test")
                report = verify_report_directory(root)
                self.assertEqual(
                    [f.figure_id for f in report.figures if f.produced], ["protocol-current"]
                )
                self.assertNotIn("rmse_mv", report.results)
                self.assertEqual(len(report.diagnostics), len(failed))
                for mode in ("spme", "dfn"):
                    self.assertEqual(f"{mode}_voltage_v" in report.trajectories, mode not in failed)
                markdown = (root / "report.md").read_text()
                self.assertIn("Skipped voltage comparison", markdown)
                self.assertNotIn("Both physics solves completed", markdown)
                self.assertNotIn("Computed SPMe", markdown)
                self.assertIn("unavailable fixture", markdown)

    def test_missing_fields_keep_valid_voltage_and_three_voltage_figures(self) -> None:
        for missing in (None, {}, {CONCENTRATION_FIELDS[0]: ((1.0,),)}):

            def solve(
                spec: PredictionSpec,
                members: tuple,
                calibration: object,
                *,
                missing: dict | None = missing,
            ) -> Prediction:
                n = len(spec.time_s)
                return Prediction(
                    requested=spec.mode,
                    used=spec.mode,
                    time_s=spec.time_s,
                    voltage_v=(3.6 if spec.mode == "spme" else 3.599,) * n,
                    concentrations_mol_m3=missing
                    if spec.mode == "spme"
                    else {key: ((1000.0,) * 20,) * n for key in CONCENTRATION_FIELDS},
                )

            with (
                self.subTest(missing=missing),
                TemporaryDirectory() as temp,
                patch("battery.tools.cell.predict", side_effect=solve),
            ):
                root = Path(temp)
                build_prediction_report(root, code_revision="test")
                report = verify_report_directory(root)
                self.assertEqual(
                    [f.figure_id for f in report.figures if f.produced], list(FIGURE_FILES)[:4]
                )
                self.assertIn("dfn_concentrations_mol_m3", report.trajectories)
                self.assertNotIn("spme_concentrations_mol_m3", report.trajectories)
                self.assertIn("missing or incomplete", (root / "report.md").read_text())
                self.assertAlmostEqual(report.results["bias_mv"], 1)
                t = tuple(report.trajectories["time_s"])
                samples = VoltageSamples(time_s=t, voltage_v=report.trajectories["dfn_voltage_v"])
                expected = score_voltage(samples, t, tuple(report.trajectories["spme_voltage_v"]))
                for k, value in expected.model_dump().items():
                    self.assertAlmostEqual(report.results[k], value)

    def test_micrometer_axes_match_pinned_stack(self) -> None:
        _, values = build_model(ModelSpec())
        for name, microns in (
            ("Negative electrode", CHEN2020_LN_UM),
            ("Separator", CHEN2020_LS_UM),
            ("Positive electrode", CHEN2020_LP_UM),
        ):
            self.assertAlmostEqual(values[f"{name} thickness [m]"] * 1e6, microns)
