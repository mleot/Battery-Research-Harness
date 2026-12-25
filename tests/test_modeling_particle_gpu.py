"""Offline tests of the single-script Colab telemetry boundary."""

import ast
import io
import json
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.particle_gpu import PREFIX, build_script, parse_sample

GOOD = {
    "status": "ok",
    "samples": 2,
    "mean_gpu_pct": 41.5,
    "peak_gpu_pct": 81,
    "peak_used_mib": 3200,
    "total_mib": 15360,
}


class ParticleGPUTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.worker = self.root / "worker.py"
        self.script = self.root / "sampled.py"
        self.output = io.StringIO()

    def execute(self, worker: str) -> None:
        self.worker.write_text(worker)
        build_script(self.worker, self.script)
        with redirect_stdout(self.output):
            exec(compile(self.script.read_bytes(), "sampled.py", "exec"), {"__name__": "__main__"})

    def test_real_worker_bytes_and_exclusive_destination(self) -> None:
        worker = Path(__file__).resolve().parents[1] / "benchmarks/particle_colab_fit.py"
        before = worker.read_bytes()
        build_script(worker, self.script)
        tree = ast.parse(self.script.read_text())
        self.assertEqual(tree.body[-1].value.args[0].value, before)
        self.assertNotIn(str(worker.parent), self.script.read_text())
        with self.assertRaises(FileExistsError):
            build_script(worker, worker)
        self.assertEqual(worker.read_bytes(), before)

    def test_sample_during_worker_and_emit_bounded_summary(self) -> None:
        with (
            patch.dict("os.environ", {"LD_LIBRARY_PATH": "/runtime/lib", "SECRET": "hidden"}),
            patch("subprocess.run") as query,
        ):
            query.side_effect = [
                subprocess.CompletedProcess([], 0, b"2, 3200, 15360\n"),
                subprocess.CompletedProcess([], 0, b"81, 3100, 15360\n"),
                FileNotFoundError(),
            ]
            self.execute(
                "if __name__ == '__main__':\n"
                "    import time\n"
                "    time.sleep(1.3)\n"
                "    print('saved fit')\n"
            )
        self.assertGreaterEqual(query.call_count, 2)
        cmd = query.call_args
        self.assertEqual(cmd.args[0][0], "nvidia-smi")
        self.assertEqual(set(cmd.kwargs["env"]), {"PATH", "LD_LIBRARY_PATH"})
        self.assertEqual(cmd.kwargs["env"]["LD_LIBRARY_PATH"], "/runtime/lib")
        self.assertEqual(cmd.kwargs["timeout"], 2)
        lines = self.output.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], "saved fit")
        self.assertEqual(parse_sample(self.output.getvalue()), GOOD)

    def test_unavailable_gpu_never_breaks_a_fit_or_leaks_tool_errors(self) -> None:
        for problem in (
            FileNotFoundError("private detail"),
            subprocess.TimeoutExpired("private detail", 2),
            subprocess.CalledProcessError(1, "private detail"),
            subprocess.CompletedProcess([], 0, b"[N/A], 1, 1024"),
            subprocess.CompletedProcess([], 0, b"100, 1025, 1024"),
            subprocess.CompletedProcess([], 0, b"55, 10, 20\n35, 15, 20\n"),
        ):
            with self.subTest(reason=problem), patch("subprocess.run", side_effect=[problem]):
                self.script.unlink(missing_ok=True)
                self.output = io.StringIO()
                self.execute("import time\ntime.sleep(.02)\nprint('fit complete')")
                output = self.output.getvalue()
                self.assertTrue(output.startswith("fit complete\n"))
                self.assertNotIn("private detail", output)
                self.assertEqual(parse_sample(output), {"status": "unavailable", "samples": 0})

    def test_worker_failure_propagates_even_if_sampling_cannot_start(self) -> None:
        with (
            patch("threading.Thread.start", side_effect=RuntimeError()),
            self.assertRaisesRegex(ValueError, "invalid checkpoint"),
        ):
            self.execute("raise ValueError('invalid checkpoint')")
        self.assertEqual(parse_sample(self.output.getvalue())["status"], "unavailable")

    def test_parse_only_one_sanitized_record(self) -> None:
        good = PREFIX + json.dumps(GOOD)
        self.assertEqual(parse_sample(f"line\r\n{good}\nfinished"), GOOD)
        for line in ("", "other " + good, good + "\n" + good, PREFIX + "[", PREFIX + " " * 550):
            self.assertIsNone(parse_sample(line))
        for invalid in (
            {"samples": False},
            {"samples": -1},
            {"samples": 5000},
            {"status": "unavailable"},
            {"mean_gpu_pct": float("nan")},
            {"mean_gpu_pct": 99},
            {"peak_gpu_pct": 101},
            {"peak_used_mib": 16000},
            {"peak_used_mib": None},
            {"total_mib": "15360"},
            {"extra": "arbitrary stdout"},
        ):
            self.assertIsNone(parse_sample(PREFIX + json.dumps(GOOD | invalid)))
