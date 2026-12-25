"""Drive-cycle report generation refuses missing measured files and keeps overlays visible."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    from benchmarks.drive_cycle_report import (
        EVIDENCE,
        FIGURE_FILES,
        MissingFigureError,
        build_drive_report,
        load_report,
        render_current,
        render_residual,
        render_voltage,
        require_produced_figures,
        write_report,
    )


@unittest.skipUnless(SIM, "install simulation extra")
class DriveReportTests(unittest.TestCase):
    def test_missing_cache_stops_without_synthetic_traces(self) -> None:
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "missing"
            with self.assertRaises(FileNotFoundError):
                build_drive_report(cache, download=False)

    def test_refuse_stale_gate_and_method_before_opening_cache(self) -> None:
        with TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            evidence = Path(directory) / "record.json"
            for key, value in [
                ("passes_all_profiles", True),
                ("initial_soc", 0.5),
                ("method_sha256", "f" * 64),
            ]:
                with self.subTest(key=key):
                    study = json.loads(EVIDENCE.read_text())
                    study[key] = value
                    evidence.write_text(json.dumps(study))
                    with self.assertRaisesRegex(ValueError, "stale"):
                        build_drive_report(missing, evidence=evidence)

    def test_existing_report_directory_is_untouched(self) -> None:
        report = load_report(EVIDENCE.parent / "tu-berlin-drives/report.json")
        with TemporaryDirectory() as directory:
            output = Path(directory)
            target = output / "original"
            target.write_text("keep")
            figure = report.figures[0].filename
            (output / figure).symlink_to(target)
            with self.assertRaises(FileExistsError):
                write_report(output, report, {figure: "overwrite"})
            self.assertEqual(target.read_text(), "keep")

    def test_voltage_overlay_keeps_modeled_traces_visible(self) -> None:
        time_s = (0.0, 1.0, 2.0)
        svg = render_voltage(
            time_s,
            (
                ("#000000", "Measured", (4.10, 4.05, 4.00)),
                ("#D55E00", "Nominal SPMe", (4.11, 4.06, 4.01)),
                ("#0072B2", "Dynamic", (4.10, 4.05, 4.00)),
            ),
        )
        self.assertNotIn('class="title"', svg)
        self.assertIn("Voltage [V]", svg)
        self.assertIn('stroke-dasharray="8 4"', svg)
        self.assertIn('stroke-dasharray="2 3"', svg)
        strokes = [
            line.split('stroke="')[1][:7]
            for line in svg.splitlines()
            if line.startswith("<polyline")
        ]
        self.assertEqual(strokes, ["#000000", "#D55E00", "#0072B2"])
        current = render_current(time_s, (0.0, -1.0, -2.0))
        self.assertIn("Current [A]", current)
        residual = render_residual(
            time_s,
            (
                ("#D55E00", "Nominal SPMe", (10.0, 8.0, 6.0)),
                ("#0072B2", "Dynamic", (1.0, -1.0, 0.5)),
            ),
        )
        self.assertIn("Residual [mV]", residual)
        self.assertEqual(len(FIGURE_FILES), 24)

    def test_require_produced_figures_rejects_unknown_id(self) -> None:
        from benchmarks.drive_cycle_report import DriveReport, FigureSpec, ReportStep

        figure = FigureSpec(
            figure_id="current-nmc068-cshvc",
            filename=FIGURE_FILES["current-nmc068-cshvc"],
            title="current",
            caption="caption",
            x_unit="s",
            y_unit="A",
            applicability="held-out",
            produced=True,
        )
        report = DriveReport(
            run_id="abc",
            title="title",
            what_ran=(ReportStep(order=1, name="step", detail="detail"),),
            inputs={},
            method_settings={},
            code_revision="rev",
            results={},
            figures=(figure,),
            applicability=("ok",),
            exclusions=("none",),
            provenance={},
            trajectories={},
        )
        require_produced_figures(report, ["current-nmc068-cshvc"])
        with self.assertRaises(MissingFigureError):
            require_produced_figures(report, ["voltage-nmc068-cshvc"])
