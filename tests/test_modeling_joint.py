"""Regression checks for the joint training objectives and spatial reconstruction."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(k) for k in ("torch", "pybamm"))
if AVAILABLE:
    import numpy as np
    import torch

    from battery.ml.joint_design import (
        SPATIAL,
        TEST_IDS,
        TRAIN_IDS,
        JointStudy,
        joint_recipe,
        spatial,
    )
    from battery.ml.joint_metrics import gain, reconstruct, region_errors
    from battery.ml.joint_network import DAMPING_V, JointResidual, inverse_map, train_joint
    from battery.ml.recovery_metrics import MatchedScores, MethodScore
    from battery.ml.state_design import StateStudy, recipe, solvers
    from battery.ml.state_response import bind_state
    from battery.simulation.solver import Trajectory
    from benchmarks.joint_train import run
    from benchmarks.state_fit import digest


@unittest.skipUnless(AVAILABLE, "install ml extras")
class JointTests(unittest.TestCase):
    def test_holdout(self) -> None:
        spec = JointStudy()
        currents = {joint_recipe(p).experiment.current_a for p in TEST_IDS}
        self.assertEqual(len(currents), 4)
        self.assertTrue(
            currents.isdisjoint(recipe(*p).experiment.current_a for p in TRAIN_IDS + TEST_IDS)
        )
        train = {tuple(q) for p in TRAIN_IDS for q in spec.parameters(p)}
        self.assertEqual(len(train), 160)
        for p in TEST_IDS:
            np.testing.assert_array_equal(spec.parameters(p), spec.parameters(TEST_IDS[0]))
            self.assertTrue(train.isdisjoint(map(tuple, spec.parameters(p))))
            self.assertFalse(np.array_equal(spec.parameters(p), StateStudy().parameters(*p)))
        with self.assertRaises(ValueError):
            joint_recipe(("chirp", 2))

    def test_damped_projection_units_sign_rank(self) -> None:
        j = np.zeros((2, 5, 4))
        j[0, :4, :] = np.eye(4) * DAMPING_V
        projection = inverse_map(j)
        err = np.array([1.0, -1.0, 0.0, 2.0, 10.0])
        np.testing.assert_allclose(projection[0] @ err, 0.001 * err[:4] / (2 * DAMPING_V))
        np.testing.assert_array_equal(projection[1] @ err, np.zeros(4))
        with self.assertRaises(ValueError):
            inverse_map(j[:, 1:, 1:])

    def test_time_and_space_order(self) -> None:
        fields = {k: np.arange(60).reshape(20, 3) + i * 60 for i, k in enumerate(SPATIAL)}
        trace = Trajectory(np.arange(3), np.zeros(3), fields, None)
        self.assertEqual(spatial(trace)[1, 2, 6], 139)
        fields[SPATIAL[0]] = np.zeros((3, 20))
        with self.assertRaises(ValueError):
            spatial(trace)

    def test_region_scores_separate_space_time_and_draws(self) -> None:
        c = np.zeros((3, 2, 5, 20))
        a = c.copy()
        a[:, 0, 2, 0] = np.array([2, 4, 20])
        np.testing.assert_allclose(region_errors(a, c), [0, 0, 4 / np.sqrt(40), 0, 0])
        with self.assertRaises(ValueError):
            region_errors(a, c[0])

    def test_reconstruction_scale_and_unsupervised_guard(self) -> None:
        net = JointResidual("joint")
        x = torch.zeros(2, 3, 18)
        c = torch.full((2, 3, 5, 20), 1000.0)
        with torch.no_grad():
            net.field_head.weight.zero_()
            net.field_head.bias.fill_(-2.0)
            net.field_scale[2] = 5
            torch.testing.assert_close(net.heads(x)[0], net(x))
            self.assertEqual(net.reconstruct(x, c)[0, 0, 2, 4].item(), 990.0)
        with self.assertRaises(ValueError):
            JointResidual("sensitivity").reconstruct(x, c)
        with self.assertRaises(ValueError):
            net.reconstruct(x, c[..., 1:])

    def test_objectives_only_consume_assigned_labels(self) -> None:
        rng = np.random.default_rng(44)
        x = rng.normal(size=(4, 10, 18))
        target = x[..., 11] + rng.normal(0, 0.001, size=(4, 10))
        j = rng.normal(0, 0.003, size=(4, 10, 4))
        delta = rng.normal(size=(4, 10, 5, 20))

        def train(arm: str, sensitivity: np.ndarray, fields: np.ndarray) -> torch.Tensor:
            m = train_joint(x, target, sensitivity, fields, arm=arm, seed=7, device="cpu", epochs=4)
            return m(torch.tensor(x, dtype=torch.float32)).detach()

        zero = np.zeros_like(j)
        for arm in ("voltage", "sensitivity", "spatial", "joint"):
            ref = train(arm, j, delta)
            self.assertEqual(
                torch.equal(ref, train(arm, zero, delta)), arm in ("voltage", "spatial")
            )
            self.assertEqual(
                torch.equal(ref, train(arm, j, -delta)), arm in ("voltage", "sensitivity")
            )

    def test_joint_response_gradient(self) -> None:
        low, _ = solvers(joint_recipe(TEST_IDS[0]))
        net = JointResidual("joint")
        net.scale[12:] = 1000.0
        fn = bind_state(low, (net,))
        q = np.array([0.05, 0.09, -0.1, 0.11])
        _, j = fn(q)
        step = np.array([0.001, 0.0, 0.0, 0.0])
        central = (fn(q + step)[0] - fn(q - step)[0]) / 0.002
        self.assertLess(np.linalg.norm(j[:, 0] - central) / np.linalg.norm(central), 0.001)

    def test_threshold_and_failure_rule(self) -> None:
        a = MethodScore(
            median_absolute_log_error=0.1,
            median_by_coordinate=(0.1,) * 4,
            bound_hits=0,
            failed_fits=0,
            failed_starts=0,
        )
        b = a.model_copy(update={"median_absolute_log_error": 0.089})
        ref = MatchedScores(observations=12, paired=8, methods={"voltage": a, "joint": b})
        self.assertTrue(gain(ref, "voltage", JointStudy()))
        self.assertFalse(gain(ref.model_copy(update={"paired": 7}), "voltage", JointStudy()))
        for change in (
            dict(failed_starts=1),
            dict(failed_fits=1),
            dict(median_absolute_log_error=0.091),
        ):
            score = ref.model_copy(
                update={"methods": {"voltage": a, "joint": b.model_copy(update=change)}}
            )
            self.assertFalse(gain(score, "voltage", JointStudy()))

    def test_colab_cleanup_no_holdout_upload(self) -> None:
        with (
            TemporaryDirectory() as tmp,
            patch("benchmarks.joint_train._check_balance"),
            patch("benchmarks.joint_train.subprocess.run") as call,
        ):
            d = Path(tmp)
            (d / "train.npz").write_bytes(b"test")
            (d / "design.json").write_text(json.dumps({"train": digest(d / "train.npz")}))
            call.side_effect = [None] * 4 + [RuntimeError("failed"), None]
            with self.assertRaisesRegex(RuntimeError, "failed"):
                run(d, True)
            cmds = [c.args[0] for c in call.call_args_list]
            self.assertEqual(cmds[-1], ["colab", "stop", "-s", cmds[0][3]])
            self.assertEqual(
                [c[-1] for c in cmds if c[1] == "upload"],
                ["train.npz", "state_network.py", "joint_network.py"],
            )

    def test_standalone_spme_reconstruction(self) -> None:
        spec = joint_recipe(TEST_IDS[0])
        net = JointResidual("joint")
        with torch.no_grad():
            net.field_head.weight.zero_()
            net.field_head.bias.fill_(1)
        result = reconstruct(spec, np.zeros(4), (net,))
        np.testing.assert_allclose(result.corrected_mol_m3, result.spme_mol_m3 + 1)
        self.assertEqual(result.corrected_mol_m3.shape, (81, 5, 20))
        with self.assertRaises(ValueError):
            reconstruct(spec.model_copy(update={"initial_soc": 0.5}), np.zeros(4), (net,))
