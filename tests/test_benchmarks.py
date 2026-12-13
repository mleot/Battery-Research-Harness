"""Run the synthetic benchmark suite, including its constructed failure cases."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.synthetic_suite import format_markdown, run_benchmarks


class SyntheticBenchmarkTests(unittest.TestCase):
    def test_every_benchmark_case_passes(self) -> None:
        destination = Path(self.enterContext(TemporaryDirectory())) / "run"
        cases = run_benchmarks(destination, cells_per_design=1, aging_cycles=3)
        failures = [case for case in cases if not case.passed]
        self.assertEqual(failures, [], msg="\n" + format_markdown(cases))
        self.assertEqual(len(cases), 11)
        with self.assertRaises(FileExistsError):
            run_benchmarks(destination)


if __name__ == "__main__":
    unittest.main()
