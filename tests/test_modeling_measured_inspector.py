"""Reject stale drive decisions and unsafe model labels in a mobile export."""

import importlib.util
import json
import unittest

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    from benchmarks.measured_inspector import EVIDENCE, render, verify_gate


@unittest.skipUnless(SIM, "install simulation dependencies")
class DriveReaderTests(unittest.TestCase):
    def test_revalidate_each_gate(self) -> None:
        data = json.loads(EVIDENCE.read_text())
        for row in data["held_out"]:
            args = (row["peak_a"], row["peak_a"] > data["fitted"]["peak_a"], row["start_s"])
            verify_gate(row, *args)
            for key in ("passes", "improves_by_10pct", "above_training_peak", "start_s", "peak_a"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verify_gate(
                        {**row, key: not row[key] if isinstance(row[key], bool) else row[key] + 1},
                        *args,
                    )

    def test_inline_payload(self) -> None:
        html = render({"unknown": "</script><script>alert(0)"})
        self.assertNotIn("</script><script>alert", html)
        self.assertNotIn("__SIMULATION__", html)
        self.assertNotIn("<script src", html)
        self.assertIn("CC BY 4.0", html)
