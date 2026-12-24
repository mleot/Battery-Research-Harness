"""Concentration transfer, chain rule, applicability and matched controls."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(p) for p in ("torch", "pybamm"))
if AVAILABLE:
    import numpy as np
    import torch

    from battery.ml.recovery_metrics import MatchedScores, MethodScore
    from battery.ml.state_design import FIELDS, StateStudy, features, recipe, solvers
    from battery.ml.state_metrics import inverse_gain, noise_diagnostic
    from battery.ml.state_network import StateResidual, train
    from battery.ml.state_response import bind_state
    from battery.simulation.parameters import COORDINATES
    from battery.simulation.solver import SimulationError, Simulator, Trajectory
    from benchmarks.state_data import TEST_IDS, TRAIN_IDS
    from benchmarks.state_fit import digest
    from benchmarks.state_train import colab


@unittest.skipUnless(AVAILABLE, "install ml extras")
class StateTests(unittest.TestCase):
    def test_splits_and_matched_draws(self) -> None:
        spec = StateStudy()
        train_currents = {recipe(*p).experiment.current_a for p in TRAIN_IDS}
        train_q = {tuple(q) for p in TRAIN_IDS for q in spec.parameters(*p)}
        self.assertEqual(len(train_currents), 16)
        self.assertEqual(len(train_q), 160)
        for p in TEST_IDS:
            self.assertNotIn(recipe(*p).experiment.current_a, train_currents)
            test = spec.parameters(*p)
            np.testing.assert_array_equal(test, spec.parameters(*TEST_IDS[0]))
            self.assertTrue(train_q.isdisjoint(map(tuple, test)))
        with self.assertRaises(ValueError):
            recipe("chirp", 2)

    def test_causal_signed_history_and_field_order(self) -> None:
        program = recipe("stairs", 0).experiment
        n = len(program.time_s)
        fields = {k: np.full(n, i * 10.0) for i, k in enumerate(FIELDS)}
        result = Trajectory(np.asarray(program.time_s), np.full(n, 3.9), fields, None)
        q = np.array([0.1, -0.2, 0.2, 0.07])
        x = features(program, result, q)
        np.testing.assert_allclose(x[1, 3], -5.6 * 15 / 3600)
        np.testing.assert_array_equal(x[0, 7:11], q)
        np.testing.assert_array_equal(x[0, 12:], np.arange(6) * 10)
        changed = program.model_copy(update={"current_a": (*program.current_a[:-1], 5.0)})
        np.testing.assert_array_equal(features(changed, result, q)[:-1], x[:-1])
        fields[FIELDS[0]][1] = np.nan
        with self.assertRaises(ValueError):
            features(program, result, q)

    def test_mask_and_training_normalization(self) -> None:
        x = np.random.default_rng(32).normal(size=(3, 12, 18))
        v = x[:, :, 11].copy()
        for states in (False, True):
            net = train(x, v, v + 0.001, seed=2, device="cpu", states=states, epochs=3)
            np.testing.assert_allclose(net.center.numpy(), x.mean((0, 1)), atol=1e-6)
            before = torch.tensor(x, dtype=torch.float32)
            after = before.clone()
            after[..., 12:] += 4
            self.assertEqual(torch.equal(net(before), net(after)), not states)
        with self.assertRaises(ValueError):
            train(x, v + 1, v, states=True, seed=2, device="cpu", epochs=1)

    def test_voltage_and_state_chain_rule(self) -> None:
        low, _ = solvers(recipe("stairs", 0))
        model = StateResidual(True)
        # Amplify concentration dependence so omitting it breaks this test.
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.scale[12:] = 1000
            for layer in (model.layers[2], model.layers[4]):
                layer.weight[0, 0] = 1
            model.layers[0].weight[0, 12] = 1
            model.layers[0].weight[0, 11] = 1
            model.layers[0].weight[0, 7] = 1
        fn = bind_state(low, (model,))
        q = np.array([0.05, -0.08, 0.03, 0.19])
        v, j = fn(q)

        def evaluate(z: np.ndarray) -> np.ndarray:
            r = low.solve(z)
            data = features(low.spec.experiment, r, z)
            return r.voltage_v + 0.001 * model(torch.from_numpy(data)).detach().numpy()

        np.testing.assert_allclose(v, evaluate(q), rtol=0, atol=1e-6)
        for column, h in zip(j.T, np.eye(4) * 0.001, strict=True):
            central = (evaluate(q + h) - evaluate(q - h)) / 0.002
            self.assertLess(np.linalg.norm(central - column) / np.linalg.norm(column), 0.001)
        with self.assertRaisesRegex(ValueError, "bounds"):
            fn(np.full(4, 0.3))
        with self.assertRaises(ValueError):
            bind_state(low, (model, StateResidual(False)))

    def test_field_sensitivities_are_opt_in_and_scalar_only(self) -> None:
        spec = recipe("wave", 0).model_copy(
            update={
                "requested_fields": ("Voltage [V]", "Negative electrolyte concentration [mol.m-3]")
            }
        )
        sim = Simulator(spec, COORDINATES)
        r = sim.solve(np.zeros(4), derivatives=True)
        self.assertIsNone(r.field_jacobians)
        self.assertEqual(r.jacobian_v.shape, (81, 4))
        with self.assertRaisesRegex(SimulationError, "scalar"):
            sim.solve(np.zeros(4), field_derivatives=True)

    def test_inverse_gate(self) -> None:
        ref = MethodScore(
            median_absolute_log_error=0.1,
            median_by_coordinate=(0.1,) * 4,
            bound_hits=0,
            failed_fits=0,
            failed_starts=0,
        )
        candidate = ref.model_copy(update={"median_absolute_log_error": 0.089})
        scores = MatchedScores(
            observations=12, paired=8, methods={"masked": ref, "state": candidate}
        )
        self.assertTrue(inverse_gain(scores, "masked", StateStudy()))
        self.assertFalse(
            inverse_gain(scores.model_copy(update={"paired": 7}), "masked", StateStudy())
        )
        for updates in (
            {"failed_fits": 1},
            {"failed_starts": 1},
            {"median_absolute_log_error": 0.091},
        ):
            changed = {"masked": ref, "state": candidate.model_copy(update=updates)}
            self.assertFalse(
                inverse_gain(scores.model_copy(update={"methods": changed}), "masked", StateStudy())
            )

    def test_remote_release_after_training_error(self) -> None:
        with (
            TemporaryDirectory() as tmp,
            patch("benchmarks.state_train._check_balance"),
            patch("benchmarks.state_train.subprocess.run") as command,
        ):
            root = Path(tmp)
            (root / "train.npz").write_bytes(b"synthetic")
            (root / "design.json").write_text(json.dumps({"train": digest(root / "train.npz")}))
            command.side_effect = [None, None, None, RuntimeError("failed"), None]
            with self.assertRaisesRegex(RuntimeError, "failed"):
                colab(root)
            calls = [c.args[0] for c in command.call_args_list]
            self.assertEqual(calls[-1], ["colab", "stop", "-s", calls[0][3]])
            self.assertEqual(
                [c[-1] for c in calls if c[1] == "upload"], ["train.npz", "state_network.py"]
            )

    def test_noise_projection_and_rank(self) -> None:
        j = np.eye(4)[None]
        obs = np.zeros((1, 4))
        noise = np.full((1, 4, 3), 0.25)
        predictions = {"masked": obs + 1, "state": obs + 0.5}
        result = noise_diagnostic(obs, predictions, dict(masked=j, state=j), noise, StateStudy())
        self.assertEqual(result.clean_medians, {"masked": 1, "state": 0.5})
        self.assertEqual(result.noisy_medians, {"masked": 0.75, "state": 0.25})
        self.assertEqual(result.state_gate_fraction, 1)
        with self.assertRaisesRegex(ValueError, "rank"):
            noise_diagnostic(obs, predictions, dict(masked=j, state=j * 0), noise, StateStudy())

    def test_changed_training_file_blocks_allocation(self) -> None:
        with TemporaryDirectory() as tmp, patch("benchmarks.state_train._check_balance") as check:
            root = Path(tmp)
            (root / "train.npz").write_bytes(b"altered")
            (root / "design.json").write_text(json.dumps({"train": "changed"}))
            with self.assertRaisesRegex(ValueError, "digest"):
                colab(root)
            check.assert_not_called()
