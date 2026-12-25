"""Budget and recovery boundaries, with no cloud calls."""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ML = all(importlib.util.find_spec(k) for k in ("torch", "pybamm"))
if ML:
    from benchmarks import particle_campaign as c
    from benchmarks import particle_session as transport
    from benchmarks.particle_session import idle_balance


@unittest.skipUnless(ML, "install ml extras")
class CampaignTests(unittest.TestCase):
    def test_idle_account_requires_positive_evidence(self) -> None:
        line = "Current balance: 597.42 compute units\n"
        self.call.return_value.stdout = line + "Active assignments: 0\n"
        self.assertEqual(idle_balance(), 597.42)
        for output in (line, line + "Active assignments: 1", "Active assignments: 0"):
            self.call.return_value.stdout = output
            with self.assertRaises(RuntimeError):
                idle_balance()

    def setUp(self) -> None:
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.path / "campaign.jsonl"
        self.balance = self.enterContext(patch.object(transport, "idle_balance", return_value=21.0))
        self.enterContext(patch.object(c, "sleep"))
        self.call = self.enterContext(patch.object(transport.subprocess, "run"))

    def test_balance_guard_and_no_accidental_reuse(self) -> None:
        for n in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                transport.Managed(self.log, n, 10)
        m = transport.Managed(self.log, 10, 1)
        with self.assertRaises(FileExistsError):
            transport.Managed(self.log, 10, 1)
        self.balance.return_value = 9
        with self.assertRaises(RuntimeError):
            m.begin("a", 400)
        self.assertEqual(m.sessions, 0)
        self.call.assert_not_called()

    def test_retries_only_safe_commands(self) -> None:
        m = transport.Managed(self.log, 10, 20)
        m.begin("abc", 400)
        failure = subprocess.CalledProcessError(1, [], stderr="Connection was lost.")
        success = subprocess.CompletedProcess([], 0, "")
        self.call.side_effect = [
            failure,
            success,
            failure,
            subprocess.CalledProcessError(1, [], stderr="bad digest"),
        ]
        with patch.object(transport, "sleep"):
            m.run("upload", (), float("inf"))
        with self.assertRaises(transport.Disconnected):
            m.run("exec", (), float("inf"))
        with self.assertRaises(subprocess.CalledProcessError):
            m.run("download", (), float("inf"))
        self.assertEqual(self.call.call_count, 4)

    def test_session_limit_and_lost_steps_are_charged(self) -> None:
        row = dict(index=2, stage="resume", completed=5000, remaining=95000)
        calls = []

        def fake(*args: object, **kw: object) -> None:
            m = kw["managed"]
            calls.append((kw["expected_completed"], kw["max_steps"]))
            m.begin(str(len(calls)), 300)
            m.issue(1000, row["completed"], float("inf"))
            if len(calls) == 1:
                m.finish()
                raise transport.Disconnected("lost")
            row["completed"] += 1000
            row["remaining"] -= 1000
            m.saved(row["completed"], 1000, "test", 22)
            m.finish()

        with (
            patch.object(c, "schedule", return_value={"progress": [row]}),
            patch.object(c, "launch", side_effect=fake),
        ):
            result = c.campaign(self.path, self.path, (2,), c.Budget(2, 2000, 300), self.log)
        self.assertEqual(calls, [(5000, 2000), (5000, 1000)])
        self.assertFalse(result["complete"])
        self.assertEqual(result["issued"], 2000)
        stats = c.summary(self.log)
        self.assertEqual(stats["1"]["updates"], 0)
        self.assertEqual(stats["2"]["updates"], 1000)
        self.assertIsNone(stats["1"]["mean_gpu_pct"])

    def test_rotate_and_no_stop_retry(self) -> None:
        m = transport.Managed(self.log, 10, 1000)
        with self.assertRaises(transport.Disconnected):
            m.issue(1000, 0, 0)
        self.assertEqual(m.remaining, 1000)
        with (
            patch.object(
                c,
                "schedule",
                return_value={
                    "progress": [dict(index=1, remaining=100, completed=0, stage="queued")]
                },
            ),
            patch.object(
                c, "launch", side_effect=subprocess.TimeoutExpired(["colab", "stop"], 90)
            ) as launch,
        ):
            with self.assertRaises(subprocess.TimeoutExpired):
                c.campaign(
                    self.path,
                    self.path,
                    (1,),
                    c.Budget(3, 10000, 3300),
                    self.path / "another.jsonl",
                )
            launch.assert_called_once()

    def test_rollup_incomplete_line(self) -> None:
        m = transport.Managed(self.log, 10, 2000)
        m.begin("first", 450)
        m.sample = {
            "status": "ok",
            "samples": 2,
            "mean_gpu_pct": 20.0,
            "peak_used_mib": 333,
            "peak_gpu_pct": 40,
            "total_mib": 1000,
        }
        m.issued = m.started
        m.saved(1000, 1000, "digest", 31.0)
        self.balance.return_value = 20.9
        m.finish()
        with self.log.open("a") as f:
            f.write('{"partial"')
        s = c.summary(self.log)["first"]
        self.assertAlmostEqual(s["units_per_1000"], 0.1)
        self.assertEqual(s["mean_gpu_pct"], 20)
        json.dumps(s, allow_nan=False)
