"""Acceptance, conservation, solver coupling and data-boundary regression tests."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

AVAILABLE = all(importlib.util.find_spec(p) for p in ("torch", "pybamm"))
if AVAILABLE:
    import numpy as np
    import torch

    from battery.domain.parameter import ParameterEstimate, ScalarParameter
    from battery.ml.acceptance import RecoveryChecks, review
    from battery.ml.field_constraints import FieldOptions, Geometry, boundary_rows, constrain
    from battery.ml.hybrid import OUTPUTS, run_hybrid
    from battery.ml.joint_design import joint_recipe
    from battery.ml.joint_network import JointResidual
    from battery.ml.measured_transfer import measured_recipe
    from battery.ml.pilot import Recovery
    from battery.ml.transfer import TransferStudy, protocol, summarize
    from battery.simulation.feedback import ElectrolyteTarget
    from battery.simulation.inference import FitAttempt, ParameterFitResult
    from battery.simulation.parameters import COORDINATES
    from battery.simulation.solver import SimulationError, Simulator, pybamm_current_a
    from benchmarks.hybrid_weights import load_ensemble
    from benchmarks.transfer import parser, settings


@unittest.skipUnless(AVAILABLE, "install ml extras")
class FieldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = Geometry.chen()
        self.ref = np.full((4, 5, 20), 1000.0)
        self.ref[:, :2] = 15000.0
        self.base = np.full((4, 2, 6), 15000.0)
        self.raw = self.ref + np.random.default_rng(7).normal(0, 15, self.ref.shape)

    def test_projection_flux_interface_inventory_and_gradient(self) -> None:
        result = constrain(self.raw, self.ref, self.base, self.geometry, FieldOptions())
        c = result.concentration_mol_m3
        grid = self.geometry.electrolyte
        np.testing.assert_array_equal(c[0], self.ref[0])
        np.testing.assert_allclose(
            c[:, 2:].reshape(4, 60) @ grid.capacity_m, 1000 * grid.capacity_m.sum(), atol=1e-14
        )
        np.testing.assert_allclose(-2 * c[:, 2, 0] + 3 * c[:, 2, 1] - c[:, 2, 2], 0, atol=1e-10)
        for i in (0, 1):
            a, b = c[:, 2 + i], c[:, 3 + i]
            np.testing.assert_allclose(
                1.5 * a[:, -1] - 0.5 * a[:, -2], 1.5 * b[:, 0] - 0.5 * b[:, 1], atol=1e-10
            )
            slope = grid.transport / grid.width_m
            np.testing.assert_allclose(
                (a[:, -1] - a[:, -2]) * slope[i], (b[:, 1] - b[:, 0]) * slope[i + 1], atol=1e-6
            )
        self.assertEqual(np.linalg.matrix_rank(boundary_rows(grid)), 6)
        r = result.radial_mol_m3
        np.testing.assert_allclose(r @ np.diff(np.linspace(0, 1, 7) ** 3), 15000)
        np.testing.assert_allclose(r[..., 0], r[..., 1])
        np.testing.assert_allclose(r[..., -1], r[..., -2])
        np.testing.assert_allclose(r[..., -1], c[:, :2])
        repeated = constrain(c, self.ref, self.base, self.geometry, FieldOptions())
        np.testing.assert_allclose(repeated.concentration_mol_m3, c, atol=1e-10)

    def test_raw_passthrough_and_independent_switches(self) -> None:
        options = FieldOptions(
            restore_initial=False, conserve_lithium=False, enforce_boundaries=False
        )
        result = constrain(self.raw, self.ref, self.base, self.geometry, options)
        np.testing.assert_array_equal(result.concentration_mol_m3, self.raw)
        self.assertIsNone(result.radial_mol_m3)
        self.assertGreater(result.after.electrolyte_inventory_relative, 0)
        bound = constrain(
            self.raw, self.ref, self.base, self.geometry, FieldOptions(conserve_lithium=False)
        )
        self.assertLess(bound.after.boundary_residual_mol_m3, 1e-9)
        self.assertGreater(bound.after.electrolyte_inventory_relative, 1e-7)

    def test_explicit_limiter_or_reject(self) -> None:
        self.raw[1, 0, 1] = -2500
        self.raw[2, 1, 0] = 90000
        with self.assertRaisesRegex(ValueError, "field checks"):
            constrain(self.raw, self.ref, self.base, self.geometry, FieldOptions())
        r = constrain(self.raw, self.ref, self.base, self.geometry, FieldOptions(limit_solid=True))
        self.assertEqual(r.limited_positions, 2)
        self.assertFalse(r.before.in_bounds)
        self.assertTrue(r.after.in_bounds)
        self.assertLess(r.after.particle_average_shift_mol_m3, 1e-8)
        self.raw[1, 2, 1] = np.nan
        with self.assertRaises(ValueError):
            constrain(self.raw, self.ref, self.base, self.geometry, FieldOptions())

    def test_invalid_options(self) -> None:
        for kwargs in (
            dict(feedback_tau_s=0),
            dict(feedback_tau_s=10, conserve_lithium=False),
            dict(limit_solid=True, conserve_lithium=False),
            dict(arm="voltage"),
            dict(tolerance=float("nan")),
        ):
            with self.assertRaises(ValueError):
                FieldOptions(**kwargs)
        for kwargs in (
            dict(soc=(0.4,)),
            dict(temperature_c=()),
            dict(profiles=("stairs", "stairs")),
            dict(include_reference=True),
        ):
            with self.assertRaises(ValueError):
                TransferStudy(**kwargs)
        with self.assertRaises(ValueError):
            summarize(TransferStudy(), [])

    def test_cli_and_sign_convention(self) -> None:
        cfg = Path(__file__).resolve().parents[1] / "examples/transfer.json"
        study = settings(
            parser().parse_args(
                [
                    "out",
                    "--config",
                    str(cfg),
                    "--arm",
                    "spatial",
                    "--no-feedback",
                    "--no-enforce-boundaries",
                    "--draws",
                    "2",
                ]
            )
        )
        self.assertEqual(study.options.arm, "spatial")
        self.assertIsNone(study.options.feedback_tau_s)
        self.assertFalse(study.options.enforce_boundaries)
        self.assertEqual(len(study.conditions()), 13)
        dis, chg = [protocol(c, "stairs").experiment for c in study.conditions()[1:3]]
        np.testing.assert_allclose(pybamm_current_a(chg), dis.current_a)
        self.assertGreater(max(chg.current_a), 0)
        self.assertTrue(FieldOptions().conserve_lithium)
        self.assertIsNone(FieldOptions().feedback_tau_s)

    def test_out_of_scope_and_corrupt_weights(self) -> None:
        with self.assertRaisesRegex(ValueError, "allow_transfer"):
            run_hybrid(
                joint_recipe(("stairs", 0)),
                np.zeros(4),
                (JointResidual("joint"),),
                FieldOptions(),
                temperature_k=283.15,
            )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            path.write_bytes(b"not weights")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_ensemble(path, "joint")

    def test_solver_feedback_and_temperature(self) -> None:
        net = JointResidual("joint")
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.field_head.bias[40:60] = 20
        q = np.zeros(4)
        spec = joint_recipe(("chirp", 0))
        r = run_hybrid(
            spec,
            q,
            (net,),
            FieldOptions(allow_transfer=True, feedback_tau_s=10),
            temperature_k=288.15,
        )
        self.assertEqual(r.transfer_axes, ("temperature",))
        self.assertGreater(np.max(abs(r.voltage_v["feedback"] - r.voltage_v["SPMe"])), 1e-6)
        self.assertLess(r.solver_checks["feedback"].total_drift_relative, 1e-10)
        self.assertLess(r.solver_checks["feedback"].collector_flux_mol_m2_s, 1e-12)
        self.assertLess(r.solver_checks["feedback"].temperature_error_k, 1e-8)

    def test_target_bound_to_draw_and_mass(self) -> None:
        spec = joint_recipe(("stairs", 0)).model_copy(update={"requested_fields": OUTPUTS})
        c = np.full((81, 60), 1000.0)
        target = ElectrolyteTarget(spec, (0.0,) * 4, 298.15, c, 10)
        sim = Simulator(spec, COORDINATES, temperature_k=298.15, feedback=target)
        with self.assertRaises(ValueError):
            sim.solve(np.ones(4) * 0.04)
        with self.assertRaises(ValueError):
            sim.response(np.zeros(4))
        c[-1] += 1
        with self.assertRaisesRegex(SimulationError, "inventory"):
            Simulator(spec, COORDINATES, temperature_k=298.15, feedback=target)
        with self.assertRaises(ValueError):
            Simulator(spec, initial_step_s=0)

    def test_regular_samples_and_step_edges(self) -> None:
        t = np.arange(1201.0)
        current = np.zeros_like(t)
        current[1:704] = -2.5
        spec = measured_recipe(t, current, 4.0, 704)
        self.assertIn(703.0, spec.experiment.time_s)
        self.assertIn(704.0, spec.experiment.time_s)
        self.assertTrue(0 < spec.initial_soc < 1)
        with self.assertRaises(ValueError):
            measured_recipe(t, -current, 4.0, 704)

    def test_rescore_without_retraining(self) -> None:
        def fit(q: float) -> ParameterFitResult:
            e = ParameterEstimate(
                log_ratio=q,
                parameter=ScalarParameter(parameter_id="R_n", unit="m", value=np.exp(q)),
            )
            return ParameterFitResult(
                attempts=(FitAttempt(start=(0.0,) * 4),),
                estimates=(e,) * 4,
                diagnostics=(),
                elapsed_s=0,
            )

        row = Recovery(
            row=1,
            noise_sd_v=0.00025,
            truth=(0.0,) * 4,
            fits={"voltage": fit(0.1), "joint": fit(0.089)},
        )
        j = np.eye(4)[None]
        default = RecoveryChecks(minimum_pairs=1)
        self.assertTrue(review([row], j, j, default).passed)
        self.assertFalse(
            review([row], j, j, RecoveryChecks(minimum_pairs=1, improvement=0.2)).passed
        )
        self.assertEqual(review([row], j * 0, j, default).excluded_rows, (1,))
        self.assertTrue(
            review([row], j * 0, j, RecoveryChecks(minimum_pairs=1, screen_truth=False)).passed
        )
