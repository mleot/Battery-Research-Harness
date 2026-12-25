"""Matched causal architectures and independently scaled SPMe training losses."""

import importlib.util
import unittest

ML = importlib.util.find_spec("torch") is not None
if ML:
    import torch

    from battery.ml.operator_zoo import (
        ARCHITECTURES,
        EXTRA_OBJECTIVES,
        _flux,
        build_model,
        objectives,
    )


@unittest.skipUnless(ML, "install ml extra")
class OperatorTests(unittest.TestCase):
    def test_trained_causal_inventory_and_rest_for_each_backend(self) -> None:
        x = torch.randn(2, 121, 36, generator=torch.Generator().manual_seed(52))
        x[:, 0] = 0
        mass = torch.arange(1, 61, dtype=x.dtype)
        mass = mass / mass.sum()
        signal = x[..., :1] * torch.linspace(-1, 1, 60)
        for name in ARCHITECTURES:
            with self.subTest(name=name):
                rng = torch.get_rng_state()
                model = build_model(name, 8, 3, step=torch.eye(60))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                twin = build_model(name, 8, 3, step=torch.eye(60))
                torch.testing.assert_close(model.state_dict(), twin.state_dict())
                optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
                # Test after updates, since the zero readout alone would pass causality.
                for _ in range(2):
                    optimizer.zero_grad()
                    (model(x, mass) - signal).square().mean().backward()
                    self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
                    optimizer.step()
                with torch.no_grad():
                    y = model(x, mass)
                    self.assertEqual(y.shape, (2, 121, 60))
                    self.assertGreater(y.abs().max().item(), 1e-7)
                    self.assertLess((y @ mass).abs().max().item(), 1e-7)
                    self.assertFalse(y[:, 0].any())
                    self.assertFalse(model(x * 0, mass).any())
                    torch.testing.assert_close(y[:, :35], model(x[:, :35], mass), atol=1e-7, rtol=0)
                    self.assertTrue(all(p.grad.norm() > 0 for p in model.parameters()))

    def test_coupled_step_orientation_and_zero_source(self) -> None:
        # A cyclic permutation distinguishes S from its transpose and conserves uniform mass.
        step = torch.eye(60).roll(1, dims=0)
        model = build_model("coupled_ode", 4, 3, step=step)
        x = torch.zeros(1, 3, 36)
        x[:, 1] = 1
        mass = torch.ones(60) / 60
        with torch.no_grad():
            model.operator.feedback.weight.zero_()
            model.operator.source.weight[0, 0] = 1
            result = model(x, mass)
        self.assertGreater(float(result[0, 1].abs().sum()), 0)
        torch.testing.assert_close(result[:, 2], result[:, 1] @ step.T)
        with self.assertRaises(ValueError):
            model(x, torch.arange(60, dtype=torch.float32))

    def test_branch_matches_existing_linear_grid_trunk(self) -> None:
        model = build_model("deeponet", 48, 113)
        branch = torch.randn(36, 48, generator=torch.Generator().manual_seed(113)) / 6
        torch.testing.assert_close(model.operator.branch, branch)
        trunk = torch.randn(48, 60, generator=torch.Generator().manual_seed(9))
        with torch.no_grad():
            model.operator.trunk.copy_(trunk)
        x = torch.ones(2, 12, 36)
        x[:, 0] = 0
        mass = torch.ones(60) / 60
        delta = 0.04 * ((x @ branch).tanh() @ trunk)
        torch.testing.assert_close(model(x, mass), delta - (delta @ mass).unsqueeze(-1))

    def test_flux_sign_harmonic_weight_and_slope_units(self) -> None:
        salt = torch.tensor([1.0, 1.2, 0.9], dtype=torch.float64)
        left = torch.tensor([0.4, 0.3], dtype=torch.float64)
        d = 8.794 * salt.square() - 39.72 * salt + 48.62
        expected = -salt.diff() / ((left / d[:-1] + (1 - left) / d[1:]) * d[0])
        torch.testing.assert_close(_flux(salt, left), expected)
        model = build_model("fno", 6, 23)
        batch = dict(
            x=torch.zeros(1, 3, 36),
            z=torch.zeros(1, 3, 60),
            mass=torch.ones(60) / 60,
            left=torch.full((59,), 0.5),
            gradient=torch.ones(1, 3, 60),
            salt=torch.ones(1, 3, 60),
            base=torch.zeros(1, 3),
            voltage=torch.tensor([[0.0, 0.0005, 0.001]]),
        )
        idx = torch.tensor([0])
        empty = idx[:0]
        result = objectives(model, batch, idx, empty, EXTRA_OBJECTIVES)
        self.assertEqual(set(result), {"voltage", "voltage_slope", "flux", "salt"})
        self.assertAlmostEqual(float(result["voltage_slope"].detach()), 1.0, places=5)
        self.assertAlmostEqual(float(result["voltage"].detach()), 5 / 3, places=5)
        self.assertEqual(float(result["salt"].detach()), 0)
        self.assertEqual(float(result["flux"].detach()), 0)
        batch["salt"][0, -1, 5] += 0.01
        changed = objectives(model, batch, idx, empty, EXTRA_OBJECTIVES)
        self.assertGreater(float(changed["flux"].detach()), 0)
        torch.testing.assert_close(result["voltage"], changed["voltage"])

    def test_physics_uses_virtual_drives_only(self) -> None:
        model = build_model("neural_ode", 8, 4)
        x = torch.ones(1, 3, 36)
        virtual = dict(
            virtual_x=x,
            virtual_z=torch.zeros(1, 3, 60),
            mass=torch.ones(60) / 60,
            left=torch.full((59,), 0.5),
            start=torch.eye(60),
            end=torch.eye(60),
            step=torch.eye(60),
        )
        idx = torch.tensor([0])
        losses = objectives(model, virtual, idx[:0], idx)
        self.assertEqual(set(losses), {"pde"})
        self.assertTrue(losses["pde"].requires_grad)
        self.assertEqual(float(losses["pde"].detach()), 0.0)
        with self.assertRaises(ValueError):
            objectives(model, virtual, idx[:0], idx, ("flux",))
        with self.assertRaises(ValueError):
            objectives(model, virtual, idx, idx, ("unknown",))
        with self.assertRaises(ValueError):
            objectives(model, virtual, idx[:0], idx[:0])
        with self.assertRaises(ValueError):
            build_model("unused", 2, 1)
        with self.assertRaises(ValueError):
            build_model("fno", 0, 1)
        with self.assertRaises(ValueError):
            model(x, torch.ones(2))
