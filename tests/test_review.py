"""Review output stays faithful to recorded evidence and observed job status."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from battery.data.adapters.parquet import LocalParquetRepository
from battery.domain.diagnostics import AnalysisWarning
from battery.tools.handlers import analyze_dcr
from battery.tools.review import analysis_review
from battery.tools.schemas import DCRRequest
from examples.synthetic_cycling import write_synthetic_dataset
from scripts.change_review import collect, render


class ReviewTests(unittest.TestCase):
    def test_partial_resistance_preserves_time_exclusions_and_source(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "pulse"
            write_synthetic_dataset(root)
            result = analyze_dcr(DCRRequest(), repo=LocalParquetRepository(root))
        row = result.summaries[0].model_copy(update={"pulses_excluded": 2})
        warning = AnalysisWarning(code="gap", severity="warning", message="Missing | samples")
        partial = result.model_copy(
            update=dict(status="partial", summaries=(row,) * 7, diagnostics=(warning,))
        )
        text = analysis_review(partial)
        self.assertIn("partial", text)
        self.assertIn(r"Missing \| samples", text)
        self.assertIn(
            f"{row.measurement_time_s} | {row.median_resistance_ohm:.7g} | {row.pulses_analyzed} | 2",
            text,
        )
        self.assertIn("First 6 of 7", text)
        self.assertIn(result.provenance.input_datasets[0].storage.content_sha256, text)
        empty = partial.model_copy(update=dict(status="not_applicable", summaries=()))
        self.assertIn("No observations", analysis_review(empty))
        self.assertNotIn("Median", analysis_review(empty))

    def test_failed_and_skipped_jobs_with_a_recorded_packet(self) -> None:
        stats = dict(run=8, skipped=1, expected_failures=0, issues=1, examples=["case.bad"])
        jobs = {
            "quality": dict(result="failure", outputs={"stats": json.dumps(stats)}),
            "modeling": dict(result="skipped", outputs={}),
        }
        story = "## Short review\n42 Ah\n![Trace](plot.jpg)\n## Full review\nOther"
        with patch(
            "scripts.change_review.git",
            side_effect=[
                "abc",
                "def",
                "docs/evidence/a/plot.jpg\0",
                "",
                "+    def test_charge(self):",
                "docs/evidence/a/README.md\ndocs/evidence/a/plot.jpg",
                story,
            ],
        ):
            record = collect("HEAD^", jobs, "Check <title>", "https://example.org")
        text = render(record)
        self.assertIn("failure | 8 | 1 | 0 | 1", text)
        self.assertIn("case.bad", text)
        self.assertIn("skipped | —", text)
        self.assertIn("42 Ah", text)
        self.assertNotIn("Other", text)
        self.assertIn("blob/abc/docs/evidence/a/plot.jpg?raw=true", text)
        self.assertEqual(record["added_test_names"], ["charge"])
        self.assertNotIn("<title>", text)

    def test_missing_comparison_is_explicit(self) -> None:
        with patch("scripts.change_review.git", return_value="abc"):
            record = collect("0" * 40, {}, "Initial push", "https://example.org")
        self.assertIn("Comparison unavailable", render(record))
        self.assertIsNone(record["changed_paths"])
