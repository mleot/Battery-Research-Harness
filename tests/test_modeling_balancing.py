"""Analytic task gradients plus the original voltage and sensitivity operator."""

from __future__ import annotations

import importlib.util
import json
import math
import unittest

TORCH = importlib.util.find_spec("torch") is not None
ML = TORCH and importlib.util.find_spec("pybamm") is not None
if TORCH:
    import torch
    from torch import nn

    from battery.ml.balancing import METHODS, Balancer
if ML:
    import numpy as np

    from battery.ml.datasets import SplitSpec, Trajectories
    from battery.ml.pilot import PilotSpec
    from battery.ml.training import train


@unittest.skipUnless(TORCH, "install torch")
class BalanceTests(unittest.TestCase):
    def test_preprojection_conflict_and_projected_update(self) -> None:
        for method, expected in (("fixed", [-2, 6]), ("pcgrad", [2, 8])):
            p = nn.Parameter(torch.tensor([1.0, 2.0]))
            policy = Balancer(method, {"pde": 2, "flux": 3}, ("pde", "flux"), 1)
            row = policy.backward({"flux": (p[1] - p[0]).square(), "pde": p[0] ** 2}, [p], 0)
            # The weighted task vectors are (4,0) and (-6,6). After projection
            # these are (2,2) and (0,6). The reported angle must stay unchanged.
            torch.testing.assert_close(p.grad, torch.tensor(expected).float())
            self.assertEqual(row["norms"]["pde"], 2)
            self.assertAlmostEqual(row["cosines"]["pde"]["flux"], -(0.5**0.5), places=6)
            self.assertEqual(row["conflicts"], 1)
            self.assertEqual(row["weighted_loss"], 5)
            self.assertAlmostEqual(row["update_norm"], math.hypot(*expected), places=5)

    def test_gradnorm_responds_to_training_rate_even_at_equal_norms(self) -> None:
        p = nn.Parameter(torch.tensor(0.0))
        policy = Balancer("gradnorm", {"a": 1, "b": 1}, ("a",), 3)
        for step in range(3):
            row = policy.backward({"a": p + 1, "b": p + 1 + step}, [p], step)
            if step < 2:
                self.assertEqual(row["weights"], {"a": 1, "b": 1})
        self.assertAlmostEqual(row["weights"]["a"], 0.975)
        self.assertAlmostEqual(row["weights"]["b"], 1.025)

    def test_annealing_uses_peak_and_mean_magnitudes(self) -> None:
        p = nn.Parameter(torch.zeros(2))
        policy = Balancer("annealing", {"flux": 1, "pde": 2}, ("pde", "flux"), 1)
        row = policy.backward({"pde": 1 + 3 * p[0], "flux": 2 + p[0] - p[1]}, [p], 0)
        self.assertEqual(row["weights"]["pde"], 2)
        self.assertAlmostEqual(row["weights"]["flux"], 0.9 + 0.1 * 6)

    def test_relative_loss_lookback_uses_initial_and_recent_values(self) -> None:
        p = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        # In the local PRNG, seed 309 selects the initial reference for step 2.
        policy = Balancer("relobralo", {"a": 1, "b": 1}, ("a",), 3, seed=309)
        for step, b in enumerate((1, 2, 2)):
            row = policy.backward({"a": p + 1, "b": p + b}, [p], step)
        self.assertAlmostEqual(row["weights"]["a"], 0.9 * 2 / (1 + math.e) + 0.1)
        self.assertAlmostEqual(sum(row["weights"].values()), 2)

    def test_curriculum_starts_with_physics_and_observes_masked_gradients(self) -> None:
        p = nn.Parameter(torch.tensor(1.0))
        policy = Balancer("curriculum", {"data": 2, "pde": 1}, ("pde",), 4)
        for step, expected in enumerate((0, 1, 2, 2)):
            row = policy.backward({"data": 2 - p, "pde": p + 1}, [p], step)
            self.assertEqual(row["weights"]["data"], expected)
            self.assertEqual(row["cosines"]["data"]["pde"], -1)
            self.assertEqual(row["conflicts"], int(expected > 0))
            self.assertEqual(p.grad.item(), 1 - expected)

    def test_zero_norm_and_disabled_objectives(self) -> None:
        for method in METHODS:
            with self.subTest(method=method):
                p = nn.Parameter(torch.zeros(2))
                policy = Balancer(method, {"a": 1, "b": 1, "c": 0}, ("a",), 2)
                for step in range(2):
                    losses = {"a": p.square().sum(), "b": 1 + p[0], "c": 1 - p[1]}
                    row = policy.backward(losses, [p], step)
                    self.assertIsNone(row["cosines"]["a"]["a"])
                    self.assertIsNone(row["cosines"]["b"]["a"])
                    self.assertEqual(p.grad[1], 0)
                    self.assertEqual(row["weights"]["c"], 0)
                    json.dumps(row, allow_nan=False)

    def test_partial_gradients_and_complex_channels(self) -> None:
        p = nn.Parameter(torch.tensor(1.0))
        q = nn.Parameter(torch.tensor([2 + 3j]))
        policy = Balancer("fixed", {"a": 1, "b": 1}, (), 1)
        row = policy.backward({"a": p**2, "b": q.abs().square().sum()}, [p, q], 0)
        self.assertEqual(p.grad, 2)
        torch.testing.assert_close(q.grad, 2 * q)
        self.assertEqual(row["cosines"]["a"]["b"], 0)

    def test_trace_sampling_does_not_change_updates(self) -> None:
        def fitted(method: str, record: bool) -> torch.Tensor:
            p = nn.Parameter(torch.tensor([0.0, 0.1]))
            policy = Balancer(method, {"a": 1, "b": 2, "c": 0.3}, ("a",), 4, seed=123)
            optimizer = torch.optim.Adam([p], lr=0.01)
            for step in range(4):
                optimizer.zero_grad()
                shared = p.tanh().sum()
                terms = {"a": (1 - shared) ** 2, "b": (p[0] + 2) ** 2, "c": (shared + 1) ** 2}
                row = policy.backward(terms, iter([p]), step, record=record)
                self.assertEqual(bool(row), record)
                optimizer.step()
            return p

        for method in METHODS:
            with self.subTest(method=method):
                self.assertTrue(torch.equal(fitted(method, True), fitted(method, False)))

    def test_invalid_inputs_and_nonfinite_gradients(self) -> None:
        for w in (-1, 0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                Balancer("fixed", {"a": w}, (), 1)
        policy = Balancer("fixed", {"a": 1}, (), 1)
        p = nn.Parameter(torch.tensor(0.0))
        for losses in ({"other": p}, {"a": p - 1}, {"a": p * math.nan}, {"a": p.detach()}):
            with self.assertRaises(ValueError):
                policy.backward(losses, [p], 0)
        with self.assertRaises(FloatingPointError):
            policy.backward({"a": p.sqrt()}, [p], 0)
        self.assertIsNone(p.grad)


@unittest.skipUnless(ML, "install the ml extra")
class SensitivityTests(unittest.TestCase):
    def test_training_splits_voltage_and_log_parameter_jacobian(self) -> None:
        rng = np.random.default_rng(17)
        data = Trajectories(
            np.arange(5.0),
            rng.random((4, 5)),
            rng.random((4, 4)),
            3 + rng.random((4, 5)),
            rng.random((4, 5, 4)),
            np.arange(4),
        )
        split = SplitSpec(seed=3, train=(0, 1, 2), test=(3,))
        plain, with_jacobian = PilotSpec(epochs=3).training(split, 5)
        baseline = train(data, split, with_jacobian)
        history = []
        instrumented = train(data, split, with_jacobian, history=history)
        self.assertAlmostEqual(instrumented.final_loss, baseline.final_loss, places=12)
        for parameter, reference in zip(
            instrumented.model.parameters(), baseline.model.parameters(), strict=True
        ):
            torch.testing.assert_close(parameter, reference, atol=1e-12, rtol=1e-12)
        self.assertEqual(len(history), 3)
        for row in history:
            self.assertGreater(row["norms"]["jacobian"], 0)
            self.assertGreater(row["norms"]["voltage"], 0)
            self.assertIsNotNone(row["cosines"]["voltage"]["jacobian"])
        adaptive = []
        train(data, split, with_jacobian, balance_method="gradnorm", history=adaptive)
        self.assertNotEqual(adaptive[0]["weights"], adaptive[-1]["weights"])
        observation_only = []
        train(data, split, plain, balance_method="pcgrad", history=observation_only)
        self.assertEqual(observation_only[-1]["weights"], {"voltage": 1})
