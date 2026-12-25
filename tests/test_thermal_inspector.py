"""Offline reader evidence binding without requiring a solver or a network."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.thermal_inspector import EVIDENCE, render


class ThermalInspectorTests(unittest.TestCase):
    def test_offline_payload_preserves_case_identity_and_heat_exclusions(self) -> None:
        html = render()
        self.assertIn("Simulation only", html)
        self.assertIn("no air temperature measurements", html)
        self.assertNotIn("__STUDY__", html)
        self.assertNotIn("https://", html)
        data = json.loads(html.split('id="study">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(data.pop("pybamm"), "26.12.0.0")
        self.assertEqual(data.pop("solver")["name"], "IDAKLU")
        self.assertEqual(data, json.loads((EVIDENCE / "thermal-dashboard.json").read_text()))
        for case in data["cases"].values():
            isothermal = case["spec"]["thermal"] == "isothermal"
            for signal in ("generated_w", "to_ambient_w"):
                self.assertEqual(case[signal] is None, isothermal)
            for key, values in case.items():
                if isinstance(values, list):
                    self.assertIn(key, html)
                    self.assertEqual(len(data["time_s"]), len(values))

    def test_altered_input_in_either_artifact_fails_before_render(self) -> None:
        names = ("thermal-aging.json", "thermal-dashboard.json")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for bad in names:
                for name in names:
                    value = json.loads((EVIDENCE / name).read_text())
                    if name == bad:
                        value["simulated"] = False
                        (root / name).write_text(json.dumps(value))
                    else:
                        (root / name).write_bytes((EVIDENCE / name).read_bytes())
                with self.assertRaisesRegex(ValueError, "unverified"):
                    render(root)
