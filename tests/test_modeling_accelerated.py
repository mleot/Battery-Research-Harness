import unittest
from importlib.util import find_spec

from pydantic import ValidationError


@unittest.skipUnless(find_spec("pybamm"), "simulation extra")
class CycleTests(unittest.TestCase):
    def test_inventory_and_matched_anchors(self) -> None:
        import numpy as np

        from battery.simulation.cycle_skipping import CycleSolver, Cycling

        solver = CycleSolver()
        config = Cycling(peak_a=4, diffusivity_m2_s=1e-19)
        ref = solver.run(config)
        fast = solver.run(config.model_copy(update={"stride": 6}))
        self.assertEqual(fast.anchors, (1, 2, 8, 14, 20))
        self.assertLess(fast.inventory_error_mol, 1e-8)
        self.assertTrue(np.all(np.diff(fast.loss_mol) > 0))
        ids = np.asarray(fast.anchors) - 1
        np.testing.assert_allclose(fast.loss_mol, ref.loss_mol[ids], atol=1e-8, rtol=0)
        np.testing.assert_allclose(fast.voltage_v, ref.voltage_v[ids], atol=1e-5, rtol=0)
        self.assertLess(ref.voltage_v[0, 6], ref.voltage_v[0, 18])

    def test_solver_failure_restarts_in_full(self) -> None:
        from unittest.mock import patch

        from battery.simulation.cycle_skipping import CycleSolver, Cycling

        solver = CycleSolver()
        with patch.object(solver, "_jump", side_effect=RuntimeError("bad projected state")):
            result = solver.run(Cycling(peak_a=2, diffusivity_m2_s=1e-19, stride=3, cycles=5))
        self.assertEqual(result.fallbacks, 1)
        self.assertEqual(result.anchors, (1, 2, 3, 4, 5))

    def test_rejected_jump_replays_full_cycles(self) -> None:
        import numpy as np

        from battery.simulation.cycle_skipping import CycleSolver, Cycling

        solver = CycleSolver()
        spec = Cycling(peak_a=2, diffusivity_m2_s=1e-19, cycles=6, stride=4, max_sei_fraction=1e-6)
        result = solver.run(spec)
        self.assertEqual(result.fallbacks, 3)
        self.assertEqual(result.anchors, tuple(range(1, 7)))
        ref = solver.run(spec.model_copy(update={"stride": 1}))
        np.testing.assert_allclose(result.voltage_v, ref.voltage_v, atol=1e-7)
        for field, value in (
            ("stride", 0),
            ("cycles", 101),
            ("diffusivity_m2_s", 0),
            ("peak_a", 5),
        ):
            with self.assertRaises(ValidationError):
                Cycling.model_validate(spec.model_dump() | {field: value})


@unittest.skipUnless(find_spec("torch") and find_spec("scipy"), "ML extra")
class PosteriorTests(unittest.TestCase):
    def test_analytic_gaussian_and_direct_boundary(self) -> None:
        import numpy as np

        from battery.ml.aging_posterior import VoltageGrid

        grid = VoltageGrid(np.array([-1.0, 0.0, 1.0]), np.array([[2.0], [3.0], [4.0]]), 0.1)
        self.assertEqual(grid.least_squares(np.array([8.0])), 1)
        self.assertAlmostEqual(grid.least_squares(np.array([2.8])), -0.2)
        posterior = grid.bayesian(np.array([3.0]))
        self.assertAlmostEqual(posterior.quantile(0.95), 0.164485, places=5)
        with self.assertRaises(ValueError):
            grid.bayesian(np.array([np.nan]))
        with self.assertRaises(ValueError):
            VoltageGrid(np.array([1.0, 0.0]), np.array([[2.0], [3.0]]), 0.1)

    def test_conditional_mass_moves_with_voltage(self) -> None:
        import numpy as np

        from battery.ml.aging_posterior import VoltageGrid

        grid = VoltageGrid(np.array([-1.0, 1.0]), np.array([[2.0], [4.0]]), 0.1)
        estimator = grid.train(seed=71, steps=100)
        for voltage in (2.4, 3.6):
            result = estimator.predict(np.array([voltage]))
            self.assertAlmostEqual(result.mass.sum(), 1)
            self.assertAlmostEqual(result.quantile(0.5), voltage - 3, delta=0.2)
            self.assertLess(result.quantile(0.05), result.quantile(0.95))

    @unittest.skipUnless(find_spec("pybamm"), "simulation extra")
    def test_unseen_discrepancy_falls_back_to_full_grid(self) -> None:
        from unittest.mock import patch

        import numpy as np

        from battery.simulation.cycle_skipping import AgingTrace, CycleSolver
        from benchmarks.accelerated_inference import GRID, compare

        def biased(solver: CycleSolver, peak: int, log_d: float, stride: int) -> AgingTrace:
            bias = 0.002 if stride > 1 and log_d == GRID[4] else 0
            return AgingTrace((1,), np.array([[log_d + bias]]), np.zeros(1), 0.0, 0)

        with patch("benchmarks.accelerated_inference.simulate", side_effect=biased):
            reference, training, info = compare(CycleSolver(), 2)
        self.assertTrue(info["full_training_fallback"])
        np.testing.assert_array_equal(reference.traces, training.traces)


class SnapshotTests(unittest.TestCase):
    def test_both_transfer_directions_and_replay(self) -> None:
        import json
        import math
        from pathlib import Path
        from statistics import median

        record = json.loads(Path("docs/evidence/accelerated-inference/report.json").read_text())
        self.assertEqual(
            [(t["source_a"], t["target_a"]) for t in record["transfers"]], [(2, 4), (4, 2)]
        )
        for t in record["transfers"]:
            self.assertEqual(len(t["rows"]), 16)
            for name, summary in t["medians"].items():
                errors = []
                for row in t["rows"]:
                    self.assertNotIn(row["log_d"], record["grid"])
                    fit = row["fits"][name]
                    errors.append(abs(fit["log_d"] - row["log_d"]))
                    rmse = 1000 * math.dist(fit["predicted_v"], row["target_v"]) / math.sqrt(25)
                    self.assertAlmostEqual(rmse, fit["rmse_mv"])
                self.assertAlmostEqual(median(errors), summary["abs_log_error"])
        self.assertFalse(record["passed_synthetic_gate"])
