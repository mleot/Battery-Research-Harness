"""Colab transfer boundaries, lossless retries and scoped shutdown without compute."""

import importlib.util
import json
import shutil
import subprocess
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ML = all(importlib.util.find_spec(p) is not None for p in ("pybamm", "torch"))
if ML:
    import numpy as np

    from battery.ml.particle import application_currents
    from battery.ml.particle_adaptive import Trial, fit
    from benchmarks import particle_colab as host
    from benchmarks import particle_colab_fit as remote
    from benchmarks import particle_worker as worker
    from benchmarks.particle_queue import plan
    from benchmarks.state_fit import digest


@unittest.skipUnless(ML, "install ml extra")
class ParticleColabTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.data / "out"
        self.spec = Trial(
            steps=6, labels=20, points=12, width=6, method="annealing", record_every=2
        )
        job = dict(length=0.1, arm="annealing", probe=True, spec=asdict(self.spec))
        self.enterContext(patch("benchmarks.particle_queue.jobs", return_value=[job]))
        x = np.random.default_rng(1).normal(size=(20, 601)).astype("float32")
        x[:, 0] = 0
        self.inputs = (np.tile(x, (500, 1)), x, np.repeat(x[:, None, :], 21, axis=1), (0.5, 0.6))
        pool, x, y, constants = self.inputs
        np.savez_compressed(
            self.data / "train.npz",
            virtual1=pool,
            x1=x,
            y1=y,
            constants=constants,
            initial=12000,
            private_note="never upload",
        )
        test = dict(id1=x, **application_currents())
        for key, current in list(test.items()):
            test[key + "_field"] = 12000 + np.cumsum(current[:, None, :], axis=-1)
        np.savez(self.data / "test.npz", **test)
        design = {k: digest(self.data / f"{k}.npz") for k in ("train", "test")}
        design.update(
            version="1.0",
            pybamm="26.12.1.0",
            cell03=None,
            labels_per_scale=10000,
            virtual_per_scale=10000,
        )
        (self.data / "design.json").write_text(json.dumps(design))
        plan(self.data, self.out)
        self.commands = []
        self.fail = None
        self.corrupt = False
        self.balance = self.enterContext(patch.object(host, "_check_balance"))
        cli = self.enterContext(patch.object(host, "subprocess"))
        cli.DEVNULL = subprocess.DEVNULL
        cli.run.side_effect = self.invoke
        self.args = (self.data, self.out, 0)

    def invoke(self, cmd: list[str], **kwargs: object) -> None:
        self.assertEqual(cmd[0], "colab")
        self.assertEqual(cmd[2], "-s")
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertGreater(kwargs["timeout"], 0)
        self.commands.append(cmd)
        name, session = cmd[1], cmd[3]
        root = self.data / session
        if name == self.fail:
            raise subprocess.TimeoutExpired(cmd, 1)
        if name == "new":
            self.assertEqual(cmd[-2:], ["--gpu", "T4"])
            root.mkdir()
        elif name == "upload":
            shutil.copyfile(cmd[-2], root / cmd[-1])
        elif name == "exec":
            env = dict(cmd[i + 1].split("=", 1) for i, value in enumerate(cmd) if value == "--env")
            directory = remote.unpack(root, env["PARTICLE_CODE"], env["PARTICLE_TRAIN"])
            contract = json.loads((directory / "contract.json").read_text())
            with np.load(root / "particle-train.npz", allow_pickle=False) as train:
                self.assertEqual(set(train.files), {"virtual", "x", "y", "constants"})
            # Exercise the real trainer and serialization locally with a simulated runtime record.
            identity = worker._identity(contract["job"], contract["design"], "cpu")
            identity["device"] = "Tesla T4"
            identity["runtime"].update(cuda="mock", deterministic=True, threads=1, cublas=":4096:8")
            with patch.object(worker, "_identity", return_value=identity):
                remote.advance(
                    root, contract, "cpu", env["PARTICLE_PRIOR"], int(env["PARTICLE_STEPS"])
                )
        elif name == "download":
            shutil.copyfile(root / cmd[-2], cmd[-1])
            if self.corrupt:
                Path(cmd[-1]).write_bytes(b"truncated")
        else:
            self.assertEqual(name, "stop")

    def test_dry_run_and_caps_never_allocate(self) -> None:
        check = host.launch(*self.args, max_steps=1)
        self.assertFalse(check["allocated"])
        self.assertEqual(check["next_steps"], 1)
        for options in (
            dict(max_steps=100001),
            dict(max_steps=0),
            dict(sync_every=1001),
            dict(max_seconds=3601),
            dict(resume=True),
        ):
            with self.subTest(**options), self.assertRaises(ValueError):
                host.launch(*self.args, execute=True, **(dict(max_steps=1) | options))
        (self.data / "train.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed train"):
            host.launch(*self.args, execute=True, max_steps=1)
        self.assertEqual(self.commands, [])
        self.balance.assert_not_called()

    def test_partial_recovery_and_local_scoring(self) -> None:
        result = host.launch(*self.args, max_steps=3, sync_every=2, execute=True)
        self.assertEqual(result["remaining_steps"], 3)
        checkpoint = self.out / "job-00.checkpoint"
        stage = self.out / "job-00"
        self.assertEqual(digest(checkpoint), result["checkpoint_sha256"])
        self.assertFalse(stage.exists())
        count = len(self.commands)
        with self.assertRaisesRegex(ValueError, "queue progress changed"):
            host.launch(*self.args, max_steps=1, expected_completed=6, resume=True, execute=True)
        self.assertEqual(len(self.commands), count)
        self.corrupt = True
        with self.assertRaisesRegex(ValueError, "digest"):
            host.launch(*self.args, max_steps=3, resume=True, execute=True)
        self.assertEqual(digest(checkpoint), result["checkpoint_sha256"])
        self.assertEqual(self.commands[-1][1], "stop")
        self.corrupt = False
        with (
            patch.object(host, "publish", side_effect=RuntimeError("scoring")),
            self.assertRaisesRegex(RuntimeError, "scoring"),
        ):
            host.launch(*self.args, max_steps=3, resume=True, execute=True)
        count = len(self.commands)
        result = host.launch(*self.args, max_steps=1, resume=True, execute=True)
        self.assertEqual(len(self.commands), count)
        self.assertEqual(result["remaining_steps"], 0)
        self.assertTrue((stage / "index.html").is_file())
        expected, _ = fit(self.spec, *self.inputs)
        with np.load(stage / "operator-000.npz", allow_pickle=False) as model:
            for key in expected:
                np.testing.assert_array_equal(model[key], expected[key])
        self.assertEqual(
            [c[3] for c in self.commands if c[1] == "new"],
            [c[3] for c in self.commands if c[1] == "stop"],
        )

    def test_salvage_ambiguous_execution_and_resume(self) -> None:
        from benchmarks.particle_session import Disconnected, Managed

        policy = Managed(self.data / "run.jsonl", 10, 9)
        log = []

        def interrupt(command: str, args: tuple[str, ...], deadline: float) -> None:
            log.append(command)
            if command == "exec" and log.count("exec") == 2:
                raise Disconnected("before write")
            self.invoke(
                ["colab", command, "-s", policy.session, *args],
                stdin=subprocess.DEVNULL,
                timeout=60,
            )
            if command == "exec":
                raise Disconnected("after write")

        with (
            patch("benchmarks.particle_session.idle_balance", return_value=20),
            patch.object(policy, "run", side_effect=interrupt),
        ):
            with self.assertRaisesRegex(Disconnected, "prior checkpoint"):
                host.launch(*self.args, max_steps=6, sync_every=3, managed=policy, execute=True)
            checkpoint = self.out / "job-00.checkpoint"
            self.assertEqual(worker.read_checkpoint(checkpoint)[1].completed, 3)
            self.assertEqual(policy.remaining, 3)
            host.launch(
                *self.args, max_steps=3, sync_every=3, managed=policy, execute=True, resume=True
            )
        self.assertEqual(log.count("exec"), 3)
        self.assertEqual(policy.remaining, 0)
        expected, _ = fit(self.spec, *self.inputs)
        with np.load(self.out / "job-00" / "operator-000.npz", allow_pickle=False) as saved:
            for k in expected:
                np.testing.assert_array_equal(saved[k], expected[k])

    def test_schedule_checks_frozen_weights(self) -> None:
        from benchmarks.particle_schedule import inspect_job

        host.launch(*self.args, max_steps=6, execute=True)
        queue = json.loads((self.out / "queue.json").read_text())
        with patch("benchmarks.particle_schedule.jobs", return_value=queue["jobs"]):
            self.assertEqual(inspect_job(self.out, 0, queue["design"])["stage"], "scored")
            stage = self.out / "job-00"
            operator = stage / "operator-000.npz"
            with np.load(operator, allow_pickle=False) as archive:
                values = dict(archive)
            values["branch"][0, 0, 0] += 1
            np.savez(operator, **values)
            report = stage / "report.json"
            info = json.loads(report.read_text())
            info["trials"][0]["sha256"] = digest(operator)
            report.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "published weights"):
                inspect_job(self.out, 0, queue["design"])

    def test_timeout_or_tamper_leaves_no_partial_result(self) -> None:
        for failure in ("new", "upload", "exec", "download", "stop"):
            self.fail = failure
            with self.subTest(failure=failure), self.assertRaises(subprocess.TimeoutExpired):
                host.launch(*self.args, max_steps=1, execute=True)
            self.assertEqual(self.commands[-1][1], "stop")
            self.assertFalse((self.out / "job-00").exists())
        # Shutdown failed after the download. Prevent reuse of a changed local checkpoint.
        (self.out / "job-00.checkpoint").write_bytes(b"damaged")
        count = len(self.commands)
        with self.assertRaisesRegex(ValueError, "digest"):
            host.launch(*self.args, max_steps=1, resume=True, execute=True)
        self.assertEqual(len(self.commands), count)
