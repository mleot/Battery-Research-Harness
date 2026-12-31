import json
import unittest
from pathlib import Path

from scripts.research_dashboard import render


class ResearchDashboardTests(unittest.TestCase):
    def test_payload_matches_archives(self) -> None:
        page = render()
        self.assertEqual(render(), page)
        self.assertNotIn("__DATA__", page)
        data = json.JSONDecoder().raw_decode(page.split("scores,gaps}=", 1)[1])[0]
        for key, folder in (("pilot", "application-mixtures"), ("large", "application-large-1225")):
            report = json.loads((Path("docs/evidence") / folder / "report.json").read_text())
            self.assertEqual(data["scores"][key], report["summary"])
            self.assertNotIn(folder, data["gaps"])
        self.assertNotIn("lg-m50-transfer", data["packets"])
        self.assertIn("application-mixtures", data["packets"])
        self.assertIn("active-sampling.json", data["gaps"])
