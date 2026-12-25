"""Exercise the Colab job lifecycle without credentials or compute."""

import ast
import importlib.util
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import colab_study as study


class NotebookCompatibilityTests(unittest.TestCase):
    def test_historical_checkout_and_pybamm_match_verified_run(self) -> None:
        # This notebook fetches historical code with its own strict PyBaMM version check.
        evidence = study.NOTEBOOK.parents[1] / "docs/evidence/physics-learning-cli.json"
        runtime = json.loads(evidence.read_text())["runtime"]
        self.assertEqual(study.REVISION, runtime["revision"])
        cells = json.loads(study.NOTEBOOK.read_text())["cells"]
        setup = next(cell for cell in cells if cell["cell_type"] == "code")
        tree = ast.parse("".join(setup["source"]))
        revision = next(
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "revision"
        )
        self.assertEqual(ast.literal_eval(revision), runtime["revision"])
        commands = (
            [item.value for item in node.elts if isinstance(item, ast.Constant)]
            for node in ast.walk(tree)
            if isinstance(node, ast.List)
        )
        install = next(args for args in commands if "pip" in args and "install" in args)
        pins = [arg for arg in install if str(arg).startswith("pybamm==")]
        self.assertEqual(pins, ["pybamm==" + runtime["pybamm"]])


@unittest.skipUnless(
    all(importlib.util.find_spec(p) for p in ("pybamm", "torch")), "install ml extras"
)
class ColabRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "study"
        self.balance = "Current balance: 3.00 compute units"
        self.commands: list[list[str]] = []
        self.fail: str | None = None
        self.runtime = {"device": "cuda", "accelerator": "Tesla T4", "revision": study.REVISION}
        self.enterContext(patch("scripts.colab_study.shutil.which", return_value="colab"))
        self.enterContext(patch("scripts.colab_study.subprocess.run", side_effect=self.invoke))
        self.verify = self.enterContext(
            patch(
                "benchmarks.verify_physics_learning.verify", return_value={"runtime": self.runtime}
            )
        )

    def invoke(self, cmd: list[str], **options: object) -> subprocess.CompletedProcess:
        self.commands.append(cmd)
        self.assertEqual(cmd[0], "colab")
        self.assertEqual(options["stdin"], subprocess.DEVNULL)
        self.assertGreater(options["timeout"], 0)
        if self.fail == cmd[1]:
            raise subprocess.TimeoutExpired(cmd, 60)
        if cmd[1] == "exec":
            notebook = Path(cmd[-1])
            self.assertTrue(notebook.is_relative_to(self.output))
            self.assertIn("BATTERY_COLAB_CLI=1", cmd)
            self.assertIn(study.REVISION, notebook.read_text())
            notebook.with_name(notebook.stem + "_output.ipynb").write_text("{}")
        if cmd[1] == "download":
            Path(cmd[-1]).write_bytes(b"test stub")
        return subprocess.CompletedProcess(cmd, 0, stdout=self.balance)

    def test_named_scope_and_release(self) -> None:
        report = study.run_study(self.output)
        self.assertEqual(json.loads(report.read_text())["runtime"], self.runtime)
        self.assertEqual(
            [c[1] for c in self.commands], ["usage", "new", "exec", "download", "stop"]
        )
        self.assertEqual(self.commands[1][-2:], ["--gpu", "T4"])
        name = (self.output / "session.txt").read_text().strip()
        self.assertTrue(all(c[2:4] == ["-s", name] for c in self.commands[1:]))
        self.verify.assert_called_once_with(self.output / study.ARCHIVE)
        with self.assertRaises(FileExistsError):
            study.run_study(self.output)
        self.assertEqual(len(self.commands), 5)

    def test_balance_preflight(self) -> None:
        for self.balance in ("Current balance: 0.00 compute units", "unknown"):
            with self.assertRaises(RuntimeError):
                study.run_study(self.output)
        self.assertTrue(all(c[1] == "usage" for c in self.commands))
        self.assertFalse(self.output.exists())

    def test_timeout_attempts_scoped_stop(self) -> None:
        for self.fail in ("new", "exec", "download", "stop"):
            with self.subTest(stage=self.fail), self.assertRaises(subprocess.TimeoutExpired):
                study.run_study(self.output / self.fail)
            self.assertEqual(self.commands[-1][1:3], ["stop", "-s"])
        self.verify.assert_not_called()

    def test_unexpected_runtime_never_verified(self) -> None:
        self.runtime.update(device="cpu", accelerator=None)
        with self.assertRaisesRegex(ValueError, "T4"):
            study.run_study(self.output)
        self.assertFalse((self.output / "verified.json").exists())
        self.assertEqual(self.commands[-1][1], "stop")
