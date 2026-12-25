"""Scheduling budgets and fail-closed behavior without paid resources."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ML = all(importlib.util.find_spec(name) for name in ("pybamm", "torch"))
if ML:
    from benchmarks.particle_schedule import ORDER, Budget, jobs, schedule


@unittest.skipUnless(ML, "install ML extras")
class ScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "design.json").write_text("{}")
        (self.root / "queue.json").write_text(json.dumps(dict(design={}, jobs=jobs())))
        self.launch = self.enterContext(patch("benchmarks.particle_schedule.launch"))

    def test_readonly_and_invalid(self) -> None:
        info = schedule(self.root, self.root)
        self.assertEqual(info["order"], ORDER)
        self.assertEqual(sum(t["remaining"] for t in info["progress"]), 2400000)
        for order in [(), (4, 4), (False,), (0,), (9,)]:
            with self.assertRaises(ValueError):
                schedule(self.root, self.root, order, budget=Budget(1, 100, 60))
        for args in [(0, 1, 1), (1, -1, 1), (1, 2, 3601), (False, 1, 1)]:
            with self.assertRaises(ValueError):
                Budget(*args)
        with (
            self.assertRaises(SystemExit),
            patch("sys.argv", ["particle_schedule", "a", "b", "--execute"]),
        ):
            from benchmarks.particle_schedule import main

            main()
        (self.root / "queue.json").write_text("{}")
        with self.assertRaises(ValueError):
            schedule(self.root, self.root, budget=Budget(1, 100, 60))
        self.launch.assert_not_called()

    def test_partial_scoring_cannot_skip(self) -> None:
        (self.root / "job-04").mkdir()
        with self.assertRaisesRegex(ValueError, "missing final"):
            schedule(self.root, self.root, budget=Budget(1, 100, 60))
        self.launch.assert_not_called()

    def test_shared_step_limit_and_resume(self) -> None:
        def row(index: int, n: int) -> dict:
            return dict(
                index=index,
                stage="scored" if n == 100000 else "resume" if n else "queued",
                completed=n,
                remaining=100000 - n,
            )

        states = [row(4, 98000), row(3, 0), row(4, 100000), row(3, 10)]
        with patch("benchmarks.particle_schedule.inspect_job", side_effect=states):
            result = schedule(self.root, self.root, (4, 3), budget=Budget(2, 2010, 180))
        self.assertEqual((result["sessions"], result["updates"]), (2, 2010))
        self.assertEqual(
            [
                (c.args[2], c.kwargs["max_steps"], c.kwargs["resume"])
                for c in self.launch.call_args_list
            ],
            [(4, 2000, True), (3, 10, False)],
        )

    def test_final_scoring_does_not_consume_a_session(self) -> None:
        def row(n: int, stage: str) -> dict:
            return dict(index=n, stage=stage, completed=100000, remaining=0)

        with patch(
            "benchmarks.particle_schedule.inspect_job",
            side_effect=[
                dict(index=4, stage="resume", completed=99999, remaining=1),
                row(3, "score"),
                row(4, "scored"),
                row(3, "scored"),
            ],
        ):
            result = schedule(self.root, self.root, (4, 3), budget=Budget(1, 1, 30))
        self.assertEqual(result["sessions"], 1)
        self.assertEqual(self.launch.call_args_list[-1].kwargs["expected_completed"], 100000)

    def test_one_session_on_500k(self) -> None:
        with patch(
            "benchmarks.particle_schedule.inspect_job",
            side_effect=[
                dict(index=5, stage="queued", completed=0, remaining=500000),
                dict(index=5, stage="resume", completed=100000, remaining=400000),
            ],
        ):
            result = schedule(self.root, self.root, (5,), budget=Budget(1, 500000, 300))
        self.assertEqual(result["updates"], 100000)
        self.launch.assert_called_once()

    def test_timeout_stops_and_no_blind_retry(self) -> None:
        self.launch.side_effect = TimeoutError("time limit")
        with self.assertRaises(TimeoutError):
            schedule(self.root, self.root, budget=Budget(8, 2000000, 3600))
        self.launch.assert_called_once()

    def test_stalled_worker(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "progress"):
            schedule(self.root, self.root, budget=Budget(2, 100000, 300))
        self.launch.assert_called_once()
