"""Report contract checks that do not require a live solver."""

import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

from battery.tools.run_report import (
    FIGURE_FILES,
    REQUIRED_REPORT_FIELDS,
    MissingFigureError,
    PredictionRunReport,
    _ticks,
    detect_code_revision,
    inspection_preview_files,
    load_report,
    redraw_figures_from_report,
    render_concentration_end_discharge,
    render_protocol_current,
    require_produced_figures,
    verify_inspection_previews,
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
        self.assertIn("phone-preview", text)
        self.assertIn("opening the phone-preview", text)

    def test_protocol_svg_records_units(self) -> None:
        svg = render_protocol_current((0.0, 15.0, 30.0), (0.0, -1.0, 0.0))
        self.assertIn("<svg", svg)
        self.assertIn("Time [s]", svg)
        self.assertIn("Current [A]", svg)
        self.assertIn('width="520"', svg)
        self.assertNotIn('class="title"', svg)
        self.assertIn("font-size: 14px", svg)
        self.assertIn("font-size: 12px", svg)

    def test_concentration_figure_uses_through_cell_x(self) -> None:
        row = tuple(float(index) for index in range(20))
        fields = {
            "Negative particle surface concentration [mol.m-3]": (row,),
            "Positive particle surface concentration [mol.m-3]": (row,),
            "Negative electrolyte concentration [mol.m-3]": (row,),
            "Separator electrolyte concentration [mol.m-3]": (row,),
            "Positive electrolyte concentration [mol.m-3]": (row,),
        }
        svg = render_concentration_end_discharge(fields, fields, 0)
        self.assertIn("x [µm]", svg)
        self.assertIn("[mol.m-3]", svg)
        self.assertIn("Anode", svg)
        self.assertIn("Cathode", svg)
        self.assertIn('width="780"', svg)
        self.assertNotIn("Region coordinate", svg)
        self.assertNotIn('class="title"', svg)

    def test_particle_panels_share_one_concentration_scale(self) -> None:
        anode = tuple(11000.0 + index for index in range(20))
        cathode = tuple(41000.0 + index for index in range(20))
        electrolyte = tuple(1000.0 + index for index in range(20))
        fields = {
            "Negative particle surface concentration [mol.m-3]": (anode,),
            "Positive particle surface concentration [mol.m-3]": (cathode,),
            "Negative electrolyte concentration [mol.m-3]": (electrolyte,),
            "Separator electrolyte concentration [mol.m-3]": (electrolyte,),
            "Positive electrolyte concentration [mol.m-3]": (electrolyte,),
        }
        svg = render_concentration_end_discharge(fields, fields, 0)
        self.assertEqual(svg.count(">10000<"), 2)
        self.assertEqual(svg.count(">40000<"), 2)
        self.assertNotIn(">11000<", svg)
        self.assertNotIn(">41000<", svg)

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
        checklist = (SNAPSHOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("What ran", markdown)
        self.assertIn("Review means opening the phone-preview", checklist)
        self.assertIn("0.2816 mV", checklist)
        self.assertIn("3.627572 V / 3.627426 V", checklist)
        verify_inspection_previews(SNAPSHOT, report)
        for name in inspection_preview_files(report):
            self.assertTrue((SNAPSHOT / name).is_file())
            self.assertIn(name, markdown)
            self.assertIn(name, checklist)
        for figure in report.figures:
            self.assertIn(figure.x_unit, figure.caption)
            self.assertIn(figure.y_unit, figure.caption)
        self.assertAlmostEqual(report.results["rmse_mv"], 0.2816234209964951, places=12)
        self.assertAlmostEqual(report.results["bias_mv"], -0.19422011566148392, places=12)
        self.assertAlmostEqual(report.results["max_absolute_mv"], 0.39968492616315743, places=12)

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

    def test_reject_unregistered_figure_paths(self) -> None:
        payload = _minimal_report(produced=True).model_dump(mode="json")
        for name, filename in (
            ("unexpected", FIGURE_FILES["voltage-overlay"]),
            ("voltage-overlay", FIGURE_FILES["protocol-current"]),
            ("voltage-overlay", "../figure.svg"),
            ("voltage-overlay", "/tmp/figure.svg"),
        ):
            payload["figures"][0].update(figure_id=name, filename=filename)
            with (
                self.subTest(filename=filename),
                self.assertRaisesRegex(ValueError, "matching filename"),
            ):
                PredictionRunReport.model_validate(payload)

    def test_reject_symlinks_in_report_package(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            files = ("report.md", "report.json", FIGURE_FILES["protocol-current"])
            for filename in files:
                directory = root / filename
                directory.mkdir()
                for source in SNAPSHOT.iterdir():
                    if source.is_file():
                        target = directory / source.name
                        if source.name == filename:
                            target.symlink_to(source)
                        else:
                            target.write_bytes(source.read_bytes())
                with (
                    self.subTest(filename=filename),
                    self.assertRaisesRegex(ValueError, "symbolic link"),
                ):
                    verify_report_directory(directory)
            linked = root / "linked"
            linked.symlink_to(SNAPSHOT, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                verify_report_directory(linked)

    def test_revision_belongs_to_imported_package(self) -> None:
        self.assertEqual(detect_code_revision("supplied"), "supplied")
        original = detect_code_revision()
        with TemporaryDirectory() as temp, chdir(temp):
            self.assertEqual(detect_code_revision(), original)
            # An installed wheel may live inside an unrelated project's checkout.
            installed = str(Path(temp) / "battery" / "tools" / "run_report.py")
            with (
                patch("battery.tools.run_report.__file__", installed),
                patch("importlib.metadata.version", return_value="test-wheel"),
                patch("battery.tools.run_report.subprocess.run", side_effect=AssertionError),
            ):
                self.assertEqual(detect_code_revision(), "test-wheel")

    def test_redraw_preflights_all_paths_before_writing(self) -> None:
        for linked in (
            "report.json",
            FIGURE_FILES["concentration-region-means"],
            "fig06c-electrolyte-means.jpg",
            "report.md",
        ):
            with self.subTest(linked=linked), TemporaryDirectory() as temp:
                root = Path(temp)
                sentinel = root / "outside"
                sentinel.write_bytes((SNAPSHOT / "report.json").read_bytes())
                if linked != "report.json":
                    (root / "report.json").write_bytes(sentinel.read_bytes())
                (root / linked).symlink_to(sentinel)
                with self.assertRaisesRegex(ValueError, "symbolic link"):
                    redraw_figures_from_report(root)
                self.assertFalse((root / FIGURE_FILES["protocol-current"]).exists())
                self.assertEqual(sentinel.read_bytes(), (SNAPSHOT / "report.json").read_bytes())
        with TemporaryDirectory() as temp:
            link = Path(temp) / "linked"
            link.symlink_to(Path(temp), target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                redraw_figures_from_report(link)

    def test_redraw_respects_exclusions_and_does_not_partially_refresh(self) -> None:
        record = json.loads((SNAPSHOT / "report.json").read_text())
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "report.json"
            record["trajectories"].pop("residual_mv")
            manifest.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "missing trajectory"):
                redraw_figures_from_report(root)
            self.assertEqual(list(root.iterdir()), [manifest])
            for figure in record["figures"][1:]:
                figure.update(produced=False, exclusion_reason="Not requested")
            manifest.write_text(json.dumps(record))
            redraw_figures_from_report(root)
            self.assertEqual(
                {p.name for p in root.iterdir()}, {"report.json", FIGURE_FILES["protocol-current"]}
            )

    def test_preview_verification_requires_local_image_and_embedding(self) -> None:
        report = _minimal_report(produced=True)
        (name,) = inspection_preview_files(report)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / name
            image.write_bytes((SNAPSHOT / name).read_bytes())
            markdown = root / "report.md"
            markdown.symlink_to(SNAPSHOT / "report.md")
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                verify_inspection_previews(root, report)
            markdown.unlink()
            markdown.write_text(name)
            with self.assertRaisesRegex(ValueError, "embed"):
                verify_inspection_previews(root, report)
            markdown.write_text(f"![Plot]({name})")
            verify_inspection_previews(root, report)
            image.write_text("placeholder")
            with self.assertRaisesRegex(ValueError, "JPEG"):
                verify_inspection_previews(root, report)

    def test_snapshot_redraw_and_panel_keys_match_record(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "report.json").write_bytes((SNAPSHOT / "report.json").read_bytes())
            report = redraw_figures_from_report(root)
            self.assertEqual(report.results["last_full_load_time_s"], 900)
            self.assertEqual(report.results["end_discharge_time_s"], 915)
            for filename in FIGURE_FILES.values():
                self.assertEqual((root / filename).read_bytes(), (SNAPSHOT / filename).read_bytes())
            for key in ("concentration-end-discharge", "concentration-region-means"):
                doc = ElementTree.parse(root / FIGURE_FILES[key])
                text = list(doc.getroot().itertext())
                self.assertEqual(text.count("SPMe"), 1)
                self.assertEqual(text.count("DFN"), 1)
                self.assertIn("Anode particle [mol.m-3]", text)
                self.assertIn("Cathode particle [mol.m-3]", text)
            self.assertIn("dashed lines for cathode particle surfaces", report.figures[-1].caption)
            self.assertIn("In the electrolyte panel", report.figures[-1].caption)
            traces = doc.findall("{*}polyline")
            self.assertEqual(
                [line.get("stroke-dasharray") for line in traces],
                [None, None, "5 3", "5 3", None, None, "5 3", "5 3", "1.5 2", "1.5 2"],
            )

    def test_small_residual_tick_range_stays_bounded(self) -> None:
        ticks = _ticks((0.0, 1e-15), 6)
        self.assertLessEqual(len(ticks), 6)
        self.assertEqual(ticks[0], 0)
        self.assertGreater(ticks[-1], 0)
        self.assertLessEqual(ticks[-1], 1.001e-15)
