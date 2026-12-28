"""Check budget boundaries without authorizing external work."""

import importlib.util
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

ML = all(importlib.util.find_spec(name) for name in ("pybamm", "torch"))
if ML:
    from benchmarks import application_mixtures as mix
    from benchmarks import particle_campaign, particle_schedule


@unittest.skipUnless(ML, "install ML extra")
class BudgetCommandTests(unittest.TestCase):
    def test_preview_and_execution_guard(self) -> None:
        out = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        run = self.enterContext(patch.object(mix, "run", return_value={"summary": {}}))
        base = ["mix", "fit", "missing", "out"]
        for flags, total in [([], 10800), (["--high-capacity"], 4500000), (["--steps", "20"], 180)]:
            with patch("sys.argv", base + flags + ["--dry-run"]):
                mix.main()
                self.assertEqual(
                    json.loads(out.getvalue().splitlines()[-1])["total_updates"], total
                )
        for flags in [
            ["--high-capacity"],
            ["--steps", "0"],
            ["--steps", "1", "--steps-per-fit", "3"],
        ]:
            with patch("sys.argv", base + flags), self.assertRaises(SystemExit) as error:
                mix.main()
            self.assertEqual(error.exception.code, 2)
        run.assert_not_called()
        with (
            patch("sys.argv", base + ["--high-capacity", "--steps-per-fit", "2"]),
            patch("torch.set_num_threads"),
        ):
            mix.main()
        self.assertEqual(run.call_args.kwargs["steps"], 2)

    def test_python_guard_precedes_archive_access(self) -> None:
        from pathlib import Path

        with self.assertRaisesRegex(ValueError, "explicit"):
            mix.run(Path("missing"), Path("out"), high_capacity=True)

    def test_total_limits(self) -> None:
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        for module in (particle_campaign, particle_schedule):
            campaign = module is particle_campaign
            invoke = self.enterContext(
                patch.object(module, "campaign" if campaign else "schedule", return_value={})
            )
            args = [
                "cli",
                "data",
                "out",
                "--order",
                "1",
                "--sessions",
                "2",
                "--session-seconds",
                "300",
            ]
            if campaign:
                args.extend(["--journal", "test.jsonl"])
                self.enterContext(patch.object(module, "summary", return_value={}))
            for suffix in [
                ["--steps", "5"],
                ["--execute", "--steps", "5", "--sessions", "9"],
                ["--execute", "--steps", "5", "--total-steps", "7"],
                ["--execute", "--steps", "0"],
            ]:
                with patch("sys.argv", args + suffix), self.assertRaises(SystemExit):
                    module.main()
            invoke.assert_not_called()
            for flag in ("--steps", "--total-steps"):
                with patch("sys.argv", args + ["--execute", flag, "5"]):
                    module.main()
                budget = invoke.call_args.args[3] if campaign else invoke.call_args.kwargs["budget"]
                self.assertEqual(budget, particle_schedule.Budget(2, 5, 300))
