"""Replay every particle policy across interruption and protect the scheduled artifacts."""

import hashlib
import importlib.util
import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ML = all(importlib.util.find_spec(p) is not None for p in ("pybamm", "torch"))
if ML:
    import numpy as np

    from battery.ml.balancing import METHODS
    from battery.ml.particle import application_currents
    from battery.ml.particle_adaptive import Trial, fit
    from battery.ml.particle_checkpoint import Chunk
    from benchmarks import particle_worker
    from benchmarks.particle_queue import launch, plan
    from benchmarks.state_fit import digest


def _history(details: dict) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "elapsed_s"} for row in details["history"]]


@unittest.skipUnless(ML, "install ml extra")
class ParticleResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        # Seed 84 triggers a ReLoBRaLo lookback just after the interruption.
        self.spec = Trial(
            steps=8,
            labels=20,
            points=10,
            width=6,
            record_every=3,
            inventory_weight=0.1,
            seed=84,
            method="annealing",
        )
        x = np.random.default_rng(42).normal(size=(20, 601))
        x[:, 0] = 0
        self.data = (x[::-1].copy(), x, np.repeat(x[:, None, :], 21, axis=1), (0.5, 0.6))

    def test_exact_resume_for_every_policy_and_single_source(self) -> None:
        controls = [
            replace(self.spec, data_weight=0),
            replace(self.spec, pde_weight=0, boundary_weight=0, inventory_weight=0),
        ]
        for spec in [*(replace(self.spec, method=m) for m in METHODS), *controls]:
            with self.subTest(trial=spec):
                expected, detail = fit(spec, *self.data)
                saves = []
                fit(spec, *self.data, chunk=Chunk(4, saves.append, every=3))
                self.assertEqual([s.completed for s in saves], [3, 4])
                observed, resumed = fit(spec, *self.data, chunk=Chunk(20, saves.append, saves[-1]))
                self.assertEqual(_history(detail), _history(resumed))
                for name in expected:
                    np.testing.assert_array_equal(expected[name], observed[name])

    def _queue(self) -> tuple[Path, Path]:
        root = Path(self.enterContext(TemporaryDirectory()))
        pool, x, y, constants = self.data
        np.savez(
            root / "train.npz", virtual1=pool, x1=x, y1=y, initial=12000.0, constants=constants
        )
        test = dict(id1=x, **application_currents())
        for key, current in list(test.items()):
            test[key + "_field"] = 12000 + np.cumsum(current[:, None, :], axis=-1)
        np.savez(root / "test.npz", **test)
        design = {k: digest(root / f"{k}.npz") for k in ("train", "test")}
        design.update(labels_per_scale=10000, virtual_per_scale=10000)
        (root / "design.json").write_text(json.dumps(design))
        # Exercise queue validation and the real worker with tiny schedules.
        jobs = [
            dict(length=0.1, arm="annealing", probe=True, spec=asdict(spec))
            for spec in (self.spec, replace(self.spec, seed=123))
        ]
        self.enterContext(patch("benchmarks.particle_queue.jobs", return_value=jobs))
        plan(root, root / "out")
        return root, root / "out"

    def test_interruption_and_scoring_retry_preserve_exact_results(self) -> None:
        root, out = self._queue()
        checkpoint = out / "job-00.checkpoint"
        destination = out / "job-00"
        args = (root, out, 0, "cpu")
        with redirect_stdout(io.StringIO()) as stdout:
            launch(*args, max_steps=2, units_per_hour=3.6)
        progress = json.loads(stdout.getvalue())
        self.assertEqual(progress["remaining_steps"], 6)
        self.assertAlmostEqual(
            progress["estimated_remaining_units"], 3 * progress["training_s"] / 1000
        )
        self.assertEqual(progress["checkpoint_sha256"], digest(checkpoint))
        self.assertFalse(destination.exists())
        with (
            patch("benchmarks.particle_worker.os.replace", side_effect=OSError("lost disk")),
            self.assertRaisesRegex(OSError, "lost disk"),
        ):
            launch(*args, max_steps=6, resume=True, every=3)
        self.assertEqual(progress["checkpoint_sha256"], digest(checkpoint))
        # An interrupted render leaves the last completed update, with no partial final report.
        with (
            patch("benchmarks.particle_worker.render", side_effect=RuntimeError("render")),
            self.assertRaisesRegex(RuntimeError, "render"),
        ):
            launch(*args, max_steps=6, resume=True)
        self.assertFalse(destination.exists())
        final_digest = digest(checkpoint)
        with (
            redirect_stdout(io.StringIO()),
            patch("torch.optim.Adam.step", side_effect=AssertionError),
        ):
            launch(*args, max_steps=1, resume=True)
        self.assertEqual(final_digest, digest(checkpoint))
        report = json.loads((destination / "report.json").read_text())
        self.assertEqual(report["progress"]["remaining_steps"], 0)
        self.assertTrue((destination / "index.html").is_file())
        trial = report["trials"][0]
        expected, details = fit(self.spec, *self.data)
        self.assertEqual(_history(trial), _history(details))
        with np.load(destination / trial["artifact"], allow_pickle=False) as arrays:
            for k in expected:
                np.testing.assert_array_equal(arrays[k], expected[k])
        with self.assertRaises(FileExistsError):
            launch(*args, max_steps=1, resume=True)

    def test_tamper_and_mismatch_fail_before_training(self) -> None:
        root, out = self._queue()
        args = (root, out, 0, "cpu")
        with self.assertRaises(ValueError):
            launch(*args, max_steps=0)
        with self.assertRaises(FileNotFoundError):
            launch(*args, max_steps=1, resume=True)
        with redirect_stdout(io.StringIO()):
            launch(*args, max_steps=2)
        checkpoint = out / "job-00.checkpoint"
        saved = checkpoint.read_bytes()
        with patch.object(particle_worker, "fit", side_effect=AssertionError):
            with self.assertRaises(FileExistsError):
                launch(*args, max_steps=1)
            with self.assertRaises(FileExistsError):
                launch(*args)
            (out / "job-01.checkpoint").write_bytes(saved)
            with self.assertRaisesRegex(ValueError, "different job"):
                launch(root, out, 1, "cpu", max_steps=1, resume=True)
            with (
                patch("platform.python_version", return_value="different"),
                self.assertRaisesRegex(ValueError, "runtime"),
            ):
                launch(*args, max_steps=1, resume=True)
            checkpoint.write_bytes(saved[:-1])
            with self.assertRaisesRegex(ValueError, "digest"):
                launch(*args, max_steps=1, resume=True)
            checkpoint.write_bytes(saved)
            (root / "train.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "changed train"):
                launch(*args, max_steps=1, resume=True)
            self.assertEqual(saved, checkpoint.read_bytes())

    def test_even_resealed_unsafe_or_inconsistent_payloads_fail(self) -> None:
        root, out = self._queue()
        args = (root, out, 0, "cpu")
        with redirect_stdout(io.StringIO()):
            launch(*args, max_steps=2)
        checkpoint = out / "job-00.checkpoint"
        with np.load(io.BytesIO(checkpoint.read_bytes()[32:]), allow_pickle=False) as saved:
            arrays = dict(saved)
        for key, value, message in (
            ("model.branch", np.array([None], dtype=object), "Object arrays"),
            ("model.branch", arrays["model.branch"][:, :1], "invalid checkpoint tensor"),
            ("adam.branch.step", np.array(1, dtype=np.float32), "Adam update count"),
        ):
            with self.subTest(key=key):
                payload = io.BytesIO()
                np.savez(payload, **{**arrays, key: value})
                raw = payload.getvalue()
                checkpoint.write_bytes(hashlib.sha256(raw).digest() + raw)
                with self.assertRaisesRegex(ValueError, message):
                    launch(*args, max_steps=1, resume=True)
