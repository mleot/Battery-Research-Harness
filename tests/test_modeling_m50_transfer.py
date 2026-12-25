"""Live transfer-report generation against verified LG M50 files."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
DATA = Path(__file__).resolve().parents[1] / "examples" / "generated" / "calibration-data"
HAS_DATA = (DATA / "LGM50_cell03.csv").is_file() and (DATA / "LGM50_cell04.csv").is_file()

if SIM:
    from battery.tools.cell import calibrated_example
    from benchmarks.m50_transfer_report import (
        FIGURE_FILES,
        SNAPSHOT,
        MissingFigureError,
        TransferReport,
        _frozen_curve,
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

    def test_refuse_symbolic_output_before_loading_or_writing(self) -> None:
        with TemporaryDirectory() as directory:
            target = Path(directory) / "target"
            target.mkdir()
            output = Path(directory) / "report"
            output.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symbolic"):
                build_transfer_report(Path(directory), output)
            self.assertEqual(list(target.iterdir()), [])

    def test_missing_figure_slot_requires_explicit_exclusion(self) -> None:
        path = Path(__file__).resolve().parents[1] / SNAPSHOT / "report.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["figures"].pop()
        with self.assertRaisesRegex(ValueError, "explicitly excluded"):
            TransferReport.model_validate(payload)

    def test_reject_a_curve_from_a_transfer_cell_or_another_file(self) -> None:
        request = calibrated_example()
        options = request.cell_calibration
        for change in ({"cell_id": "LGM50_cell03"}, {"source_sha256": "0" * 64}):
            curve = options.curve.model_copy(update=change)
            wrong = options.model_copy(update={"curve": curve})
            example = request.model_copy(update={"cell_calibration": wrong})
            with patch("battery.tools.cell.calibrated_example", return_value=example):
                with self.assertRaisesRegex(ValueError, "verified cell 02"):
                    _frozen_curve()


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
