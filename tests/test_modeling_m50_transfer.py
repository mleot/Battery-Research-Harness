"""Live transfer-report generation against verified LG M50 files."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SIM = importlib.util.find_spec("pybamm") is not None
DATA = Path(__file__).resolve().parents[1] / "examples" / "generated" / "calibration-data"
HAS_DATA = (DATA / "LGM50_cell03.csv").is_file() and (DATA / "LGM50_cell04.csv").is_file()

if SIM:
    from benchmarks.m50_transfer_report import (
        FIGURE_FILES,
        MissingFigureError,
        build_transfer_report,
        render_voltage,
        require_produced_figures,
        verify_report_directory,
    )


@unittest.skipUnless(SIM, "install simulation extra")
class TransferReportPlotTests(unittest.TestCase):
    def test_voltage_svg_keeps_units_and_measured_series(self) -> None:
        svg = render_voltage(
            (0.0, 1.0, 2.0),
            (
                ("#000000", "Measured", (4.1, 4.0, 3.9)),
                ("#0072B2", "Calibrated SPMe", (4.09, 3.99, 3.89)),
            ),
            x_label="Time [h]",
            x_digits=1,
        )
        self.assertIn("Time [h]", svg)
        self.assertIn("Voltage [V]", svg)
        self.assertIn("Measured", svg)
        self.assertIn("Calibrated SPMe", svg)
        self.assertIn('stroke-dasharray="8 4"', svg)
        self.assertNotIn('class="title"', svg)
        self.assertIn('width="520"', svg)

    def test_missing_measured_file_stops_before_plotting(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                build_transfer_report(Path(directory), Path(directory) / "out")


@unittest.skipUnless(SIM and HAS_DATA, "need simulation extra and verified LG M50 files")
class TransferReportRunTests(unittest.TestCase):
    def test_live_report_overlays_measured_voltage(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "report"
            report = build_transfer_report(DATA, output, code_revision="fixture")
            verified = verify_report_directory(output)
            self.assertEqual(verified.run_id, report.run_id)
            self.assertTrue(report.results["measured_voltage"])
            produced = tuple(figure.figure_id for figure in report.figures if figure.produced)
            self.assertEqual(produced, tuple(FIGURE_FILES))
            require_produced_figures(report, produced)
            with self.assertRaises(MissingFigureError):
                require_produced_figures(report, ("not-a-figure",))
            svg = (output / FIGURE_FILES["cal-voltage-c03-s07"]).read_text(encoding="utf-8")
            self.assertIn("Measured", svg)
            measured = report.trajectories["c03-s07"]["calibration"]["measured_v"]
            self.assertGreater(measured[0], 3.9)
