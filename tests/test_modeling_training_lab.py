"""Regression coverage for the queue, gradients, data boundary and raw solver evaluation."""

import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ML = all(importlib.util.find_spec(p) for p in ("torch", "pybamm"))
if ML:
    import numpy as np
    import torch

    from battery.ml.hybrid_study import Trial, fit, restore
    from battery.ml.operator_zoo import build_model
    from battery.ml.spme_design import inputs, operators, reference
    from battery.ml.spme_dynamics import TIMES
    from battery.ml.study_metrics import Drive, aggregate, frontier, seed_summary
    from battery.simulation.spme_operator import cell
    from benchmarks.condition_train import run_colab
    from benchmarks.lab_predict import predict
    from benchmarks.lab_predict import render as render_drive
    from benchmarks.lab_report import V1_SOURCES, compatible, evaluate, load_runs, render
    from benchmarks.particle_capacity import schedule as particle_schedule
    from benchmarks.state_fit import digest
    from benchmarks.training_lab import launch, prepare, schedule


@unittest.skipUnless(ML, "install ml extras")
class TrainingLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.includes = Trial(
            steps=4, labels=1, virtual=2, width=8, record_every=2, flux=0.1, voltage_slope=0.1
        )
        cls.current = np.sin(TIMES / 55)
        salt, voltage, gradient, base = reference((cls.current, 0.55, 25.0))
        cls.train = dict(
            **operators(),
            **inputs(cls.current[None]),
            base=base[None],
            salt=salt[None],
            voltage=voltage[None],
            gradient=gradient[None],
        )
        virtual = inputs(np.stack([np.sin(TIMES / 65), -cls.current]))
        cls.train.update(virtual_x=virtual["x"], virtual_z=virtual["z"])

    def test_legacy_archive_for_replay_only(self) -> None:
        manifest = dict(sources=V1_SOURCES.copy(), trials=[dict(architecture="deeponet")])
        self.assertTrue(compatible(manifest, {}))
        manifest["trials"][0]["architecture"] = "linear"
        self.assertFalse(compatible(manifest, {}))
        manifest["trials"][0]["architecture"] = "deeponet"
        manifest["sources"]["balancing"] = "tampered"
        self.assertFalse(compatible(manifest, {}))

    def test_coupled_feedback_and_diffusion_affect_future(self) -> None:
        spec = replace(self.includes, architecture="coupled_ode")
        model, _ = fit(self.train, spec, "cpu")
        archive = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
        x = torch.tensor(self.train["x"], dtype=torch.float32)
        mass = torch.tensor(self.train["mass"], dtype=torch.float32)
        with torch.no_grad():
            baseline = model(x, mass)
            for key in ("operator.feedback.weight", "operator.step"):
                changed = restore(spec, archive)
                torch.testing.assert_close(changed(x, mass), baseline)
                if key == "operator.step":
                    changed.operator.step.copy_(torch.eye(60))
                else:
                    changed.operator.feedback.weight.zero_()
                y = changed(x, mass)
                torch.testing.assert_close(y[:, :2], baseline[:, :2])
                self.assertGreater(float((y[:, 2:] - baseline[:, 2:]).abs().max()), 1e-9)
            archive["operator.step"][0, 0] = 3
            with self.assertRaises(ValueError):
                restore(spec, archive)

    def test_contract_and_schedule(self) -> None:
        for kwargs in (
            {"labels": 0},
            {"virtual": -1},
            {"pde": 0.0},
            {"steps": 1, "method": "curriculum"},
            {"method": "typo"},
            {"architecture": "unknown"},
            {"salt": float("nan")},
            {"salt": 0.0, "voltage": 0.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Trial(**kwargs)
        for key, n in (
            ("replicated", 36),
            ("pilot", 12),
            ("cross", 48),
            ("families", 8),
            ("single", 1),
            ("scale", 24),
        ):
            self.assertEqual(len(set(schedule(Trial(), key))), n)
        with self.assertRaises(ValueError):
            fit(self.train, replace(self.includes, labels=2), "cpu")
        self.assertEqual({s.seed for s in schedule(Trial(seed=42), "scale")}, {42, 56, 68})
        with self.assertRaisesRegex(ValueError, "scale fixes"):
            schedule(Trial(labels=2), "scale")

    def test_seed_ranges_keep_test_separate(self) -> None:
        def scores(n: float) -> dict:
            return dict(voltage_rmse_mv=n, salt_rmse_mol_m3=n * 2, peak_mv=n * 3)

        rows = [dict(metrics=scores(n), test_metrics=scores(n + 10)) for n in (5, 1, 3)]
        result = seed_summary(rows)
        self.assertEqual(result["metrics"]["voltage_rmse_mv"], dict(low=1, high=5, median=3))
        self.assertEqual(
            result["test_metrics"]["voltage_rmse_mv"], dict(low=11, high=15, median=13)
        )
        with self.assertRaises(ValueError):
            seed_summary([])

    def test_colab_failure_releases_only_own_session(self) -> None:
        def fail_training(command: list[str], **kwargs: object) -> None:
            if command[1] == "exec":
                raise RuntimeError("interrupted")

        data = self._archive()
        with (
            patch("benchmarks.condition_train._check_balance"),
            patch("benchmarks.condition_train.subprocess.run", side_effect=fail_training) as cli,
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            run_colab(data, digest(data / "train.npz"), "lab", data / "weights.npz")
        calls = [c.args[0] for c in cli.call_args_list]
        session = (data / "session.txt").read_text().strip()
        self.assertEqual({c[3] for c in calls}, {session})
        self.assertEqual(calls[-1], ["colab", "stop", "-s", session])
        self.assertEqual(
            {c[-1] for c in calls if c[1] == "upload"},
            {
                "train.part00000",
                "hybrid_study.py",
                "operator_zoo.py",
                "balancing.py",
                "spme_training.py",
            },
        )

    def test_matched_capacity_study(self) -> None:
        trials = particle_schedule(1000, 41, (48, 96), (100, 1000))
        self.assertEqual(len(set(trials)), 14)
        self.assertEqual(sum(t.data_weight == 0 for t in trials), 2)
        self.assertEqual(sum(t.pde_weight == 0 for t in trials), 4)
        with self.assertRaises(ValueError):
            particle_schedule(10, 10, (48, 48), (100,))

    def test_controls_and_logging(self) -> None:
        for mode, removed, losses in (
            ("physics", ("x", "salt", "voltage", "gradient", "base", "z"), {"pde"}),
            (
                "data",
                ("virtual_x", "virtual_z", "step", "start", "end"),
                {"salt", "voltage", "flux", "voltage_slope"},
            ),
        ):
            spec = replace(self.includes, mode=mode)
            clean = {k: v for k, v in self.train.items() if k not in removed}
            model, info = fit(clean, spec, "cpu")
            self.assertEqual(set(info["history"][0]["losses"]), losses)
            self.assertEqual([h["step"] for h in info["history"]], [0, 2, 3])
            other, _ = fit(self.train, replace(spec, record_every=1), "cpu")
            torch.testing.assert_close(model.state_dict(), other.state_dict(), rtol=0, atol=0)

    def test_units_projection_and_voltage_limits(self) -> None:
        drive = Drive.prepare(cell(0.55, 25.0), self.current)
        op = build_model("deeponet", 8, 41)
        v, c = drive.predict(op)
        np.testing.assert_allclose(v, self.train["base"][0], atol=1e-11, rtol=0)
        row = drive.compare(op, v + 0.0003, c - 0.002)
        self.assertAlmostEqual(row["voltage_rmse_mv"], 0.3)
        self.assertAlmostEqual(row["salt_rmse_mol_m3"], 2.0)
        self.assertLess(row["max_inventory_error_mol_m3"], 1e-5)
        np.testing.assert_allclose(row["salt_mol_m3"], c[:, 0] * 1000)
        with self.assertRaisesRegex(ValueError, "cutoffs"):
            Drive.prepare(cell(0.70, 35.0), np.full(len(TIMES), 4.0)).predict(op)
        with self.assertRaises(ValueError):
            drive.compare(op, v[:-1], c)

    def test_ties_and_pooled_rmse(self) -> None:
        self.assertEqual(
            frontier(np.array([[1, 2], [2, 1], [2, 2], [1, 2]])), [True, True, False, True]
        )
        with self.assertRaises(ValueError):
            frontier(np.array([[1, np.nan]]))
        rows = [
            dict(
                voltage_rmse_mv=n,
                salt_rmse_mol_m3=n,
                peak_mv=n,
                max_inventory_error_mol_m3=0,
                initial_error_mol_m3=0,
            )
            for n in (3, 4)
        ]
        self.assertAlmostEqual(aggregate(rows)["voltage_rmse_mv"], np.sqrt(12.5))

    def _archive(self) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        np.savez(root / "train.npz", **self.train)
        for name, scale in (("validation", 0.7), ("test", 1.1)):
            i = self.current * scale
            c, v, _, _ = reference((i, 0.55, 25.0))
            np.savez(
                root / f"{name}.npz",
                current=i[None],
                settings=[[0.55, 25.0]],
                salt=c[None],
                voltage=v[None],
            )
        (root / "design.json").write_text(
            json.dumps({k: digest(root / f"{k}.npz") for k in ("train", "validation", "test")})
        )
        return root

    def test_changed_propagator_rejected_even_if_conservative(self) -> None:
        data = self._archive()
        out = data / "study"
        prepare(data, out, [replace(self.includes, architecture="coupled_ode")])
        launch(out, False)
        load_runs(out)
        path = out / "weights.npz"
        with np.load(path, allow_pickle=False) as archive:
            values = dict(archive)
        values["0.operator.step"] = np.eye(60, dtype=np.float32)
        np.savez(path, **values)
        (out / "weights.sha256").write_text(digest(path))
        with self.assertRaisesRegex(ValueError, "physical diffusion"):
            load_runs(out)

    def test_queue_fit_inspect_and_tamper(self) -> None:
        data = self._archive()
        out = data / "study"
        prepare(data, out, [self.includes, replace(self.includes, method="pcgrad")])
        with np.load(out / "train.npz", allow_pickle=False) as bundle:
            self.assertNotIn("current", bundle)
            self.assertEqual(len(bundle["salt"]), 1)
        launch(out, False)
        with self.assertRaises(FileExistsError):
            launch(out, False)
        report = evaluate(data, out)
        self.assertEqual([p["split"] for p in report["profiles"]], ["validation", "test"])
        for row in report["runs"]:
            self.assertAlmostEqual(
                row["metrics"]["voltage_rmse_mv"], row["predictions"][0]["voltage_rmse_mv"]
            )
            self.assertAlmostEqual(
                row["test_metrics"]["voltage_rmse_mv"], row["predictions"][1]["voltage_rmse_mv"]
            )
        self.assertEqual(len(report["groups"]), 2)
        request = dict(time_s=[0, 300, 600], current_a=[-1, 1, 0], initial_soc=0.55)
        new = predict(out, 1, request)
        self.assertEqual(new["trial"]["method"], "pcgrad")
        self.assertEqual(len(new["prediction"]["voltage_v"]), 121)
        self.assertEqual(np.shape(new["prediction"]["salt_mol_m3"]), (121, 60))
        values = new["prediction"]
        np.testing.assert_allclose(
            np.subtract(values["salt_mol_m3"], values["baseline_salt_mol_m3"]),
            values["correction_mol_m3"],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            1000 * np.subtract(values["voltage_v"], values["baseline_voltage_v"]),
            values["voltage_change_mv"],
            atol=1e-10,
        )
        np.testing.assert_array_equal(values["correction_mol_m3"][0], np.zeros(60))
        page = render_drive(dict(new, unsafe="</script><script>"))
        self.assertNotIn("__DRIVE_JSON__", page)
        self.assertNotIn("</script><script>", page)
        self.assertNotIn("<script src=", page)
        with self.assertRaises(ValueError):
            predict(out, 1, dict(request, initial_soc=0.3))
        with self.assertRaises(ValueError):
            predict(out, -1, request)
        html = render({**report, "unsafe": "</script><script>alert(1)"})
        self.assertNotIn("__EXPERIMENT_JSON__", html)
        self.assertNotIn("</script><script>alert", html)
        (out / "weights.sha256").write_text("invalid")
        with self.assertRaisesRegex(ValueError, "model archive"):
            load_runs(out)

    def test_changed_queue_never_allocates(self) -> None:
        data = self._archive()
        out = data / "planned"
        schedule_file = out / "schedule.json"
        design = prepare(data, out, [self.includes])
        design["trials"][0]["steps"] = 20000
        schedule_file.write_text(json.dumps(design))
        with (
            patch("benchmarks.training_lab.run_colab") as allocate,
            self.assertRaisesRegex(ValueError, "schedule"),
        ):
            launch(out, True)
        allocate.assert_not_called()
        (data / "validation.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare(data, data / "other", [self.includes])

    def test_large_jobs_are_individually_gated(self) -> None:
        from benchmarks.particle_queue import jobs, launch, plan

        data = self._archive()
        out = data / "full"
        design_file = data / "design.json"
        design = json.loads(design_file.read_text())
        design.update(labels_per_scale=10000, virtual_per_scale=10000)
        design_file.write_text(json.dumps(design))
        plan(data, out)
        entries = jobs()
        self.assertEqual(len(entries), 9)
        self.assertTrue(entries[0]["probe"])
        self.assertEqual(entries[0]["spec"]["steps"], 20)
        self.assertEqual([r["spec"]["steps"] for r in entries[1:]], [100000] * 4 + [500000] * 4)
        with self.assertRaisesRegex(ValueError, "index"):
            launch(data, out, -1, "cpu")
        with patch("benchmarks.particle_queue.run", side_effect=RuntimeError("stop")) as fit:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                launch(data, out, 0, "cpu")
            fit.assert_called_once()
            self.assertEqual(fit.call_args.args[3][0].steps, 20)
        entries[0]["spec"]["steps"] = 500000
        (out / "queue.json").write_text(json.dumps(dict(design=design, jobs=entries)))
        with self.assertRaisesRegex(ValueError, "schedule"):
            launch(data, out, 0, "cpu")
