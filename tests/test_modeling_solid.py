"""Scientific and adapter regressions for particle coupling and measured replay."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

SIM = importlib.util.find_spec("pybamm") is not None
EXAMPLES = Path(__file__).resolve().parents[1] / "battery/tools/examples"
if SIM:
    import numpy as np

    from battery.ml.adaptive import check_particles
    from battery.ml.conditions import cases
    from battery.ml.field_constraints import RADIAL, Geometry
    from battery.ml.joint_design import SPATIAL
    from battery.ml.radii import RadiusPair, compare_radii
    from battery.ml.replay import VoltageSamples, adjusted_rmse_mv, discharge_windows, score_voltage
    from battery.simulation.models import ModelSpec, SimulationSpec, build_model
    from battery.simulation.parameters import COORDINATES
    from battery.simulation.solid import DEVIATIONS
    from battery.simulation.solver import Simulator
    from battery.tools.cell import (
        EXAMPLE,
        RadiusRequest,
        ReplayRequest,
        fit_particle_radii,
        replay_cell,
    )
    from battery.tools.ensemble import load_ensemble


@unittest.skipUnless(SIM, "install simulation extra")
class SolidTests(unittest.TestCase):
    def test_particle_mean_voltage_and_derivatives(self) -> None:
        c = cases("test")[0]
        request = SimulationSpec(
            experiment=c.experiment(),
            initial_soc=c.soc,
            requested_fields=("Voltage [V]", *SPATIAL, *RADIAL, *DEVIATIONS, "Solid OCP shift [V]"),
        )
        q = np.asarray(c.q)
        source = load_ensemble("solid")[1][0]
        sim = Simulator(
            request,
            COORDINATES,
            temperature_k=c.temperature_c + 273.15,
            neural_source=source,
            solid=True,
        )
        result = sim.solve(q, derivatives=True)
        geometry = Geometry.chen()
        check_particles(result, geometry)
        _, params = build_model(ModelSpec())
        shift = np.zeros(len(result.time_s))
        for i, side in enumerate(("Negative", "Positive")):
            delta = result.fields[DEVIATIONS[i]]
            self.assertEqual(delta.shape, (6, 20, 81))
            np.testing.assert_allclose(delta[:, :, 0], 0, atol=1e-8)
            np.testing.assert_allclose(delta.mean(1), 0, atol=1e-6)
            self.assertGreater(np.max(abs(delta)), 1)
            surf = result.fields[SPATIAL[i]]
            np.testing.assert_allclose(
                surf.mean(0), result.fields[RADIAL[i]][-1], atol=1e-6, rtol=0
            )
            ocp = params[f"{side} electrode OCP [V]"]
            local = surf / geometry.maximum_mol_m3[i]
            shift += (2 * i - 1) * (ocp(local).mean(0) - ocp(local.mean(0)))
        np.testing.assert_allclose(shift, result.fields["Solid OCP shift [V]"], atol=1e-10)
        self.assertGreater(np.max(abs(shift)), 1e-7)
        for i in (2, 3):
            h = np.eye(4)[i] * 0.002
            finite = (sim.solve(q + h).voltage_v - sim.solve(q - h).voltage_v) / 0.004
            self.assertLess(
                np.linalg.norm(finite - result.jacobian_v[:, i]) / np.linalg.norm(finite), 0.002
            )
        result.fields[DEVIATIONS[0]][0, 0, -1] += 1
        with self.assertRaises(ValueError):
            check_particles(result, geometry)
        with self.assertRaises(ValueError):
            Simulator(request, COORDINATES, solid=True)

    def test_discharge_sign_alignment_and_scoring(self) -> None:
        t = np.arange(0.0, 3601.0, 30.0)
        i = np.full_like(t, -0.5)
        v = np.full_like(t, 3.7)
        temp = np.full_like(t, 25.0)
        p, y = discharge_windows(t, i, v, temp, (1200,), 5)[0]
        self.assertAlmostEqual(p.initial_soc, 1 - 1 / 30)
        self.assertEqual(y.time_s[0], 30)
        self.assertEqual(len(y.time_s), 40)
        with self.assertRaises(ValueError):
            discharge_windows(t, -i, v, temp, (1200,), 5)
        with self.assertRaises(ValueError):
            discharge_windows(t, i, v, temp, (2410,), 5)
        samples = VoltageSamples(time_s=(5, 10), voltage_v=(3.55, 3.51))
        score = score_voltage(samples, (0, 10), (3.62, 3.52))
        self.assertAlmostEqual(score.bias_mv, 15)
        self.assertAlmostEqual(score.rmse_mv, np.sqrt(250))
        self.assertAlmostEqual(adjusted_rmse_mv(score, 15), 5)
        with self.assertRaises(ValueError):
            score_voltage(samples, (0, 9), (3.62, 3.52))
        with self.assertRaises(ValidationError):
            VoltageSamples(time_s=(1, 1), voltage_v=(3, 4))

    def test_replay_flags_mismatch_without_changing_prediction(self) -> None:
        request = ReplayRequest(
            profile=EXAMPLE, samples=VoltageSamples(time_s=(10.0, 90.0), voltage_v=(3.0, 3.0))
        )
        result = replay_cell(request)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.diagnostics[0].code, "indicator_exceeded")
        self.assertEqual(result.prediction.used, "corrected")
        with self.assertRaises(ValidationError):
            ReplayRequest(
                profile=EXAMPLE, samples=VoltageSamples(time_s=(10, 1201), voltage_v=(3, 3))
            )

    def test_radius_screen_and_recovery(self) -> None:
        req = RadiusRequest.model_validate_json((EXAMPLES / "fit-radii.json").read_text())
        result = fit_particle_radii(req)
        self.assertEqual(result.status, "success", result.diagnostics)
        self.assertTrue(result.recovery.all_parameters.diagnostics)
        np.testing.assert_allclose(
            [e.log_ratio for e in result.recovery.fit.estimates], [0.08, -0.08], atol=1e-5
        )
        # Synthetic comparator check with a known improvement and one failed start.
        base = result.recovery
        truth = (0.08, -0.08)

        def shifted(error: float) -> object:
            estimates = tuple(
                e.model_copy(update={"log_ratio": q + error})
                for e, q in zip(base.fit.estimates, truth, strict=True)
            )
            return base.model_copy(
                update={"fit": base.fit.model_copy(update={"estimates": estimates})}
            )

        pair = RadiusPair(truth=truth, spme=shifted(0.02), solid=shifted(0.015))
        self.assertTrue(compare_radii((pair,) * 8)["passed"])
        self.assertFalse(compare_radii((pair,) * 7)["passed"])
        fail = pair.solid.fit.attempts[0].model_copy(update={"failure": "did not converge"})
        bad = pair.solid.model_copy(
            update={
                "fit": pair.solid.fit.model_copy(
                    update={"attempts": (fail, *pair.solid.fit.attempts[1:])}
                )
            }
        )
        self.assertFalse(
            compare_radii((pair,) * 7 + (pair.model_copy(update={"solid": bad}),))["passed"]
        )
        rest = req.profile.model_copy(update={"current_a": (0.0,) * len(req.observations_v)})
        unavailable = fit_particle_radii(req.model_copy(update={"profile": rest}))
        self.assertEqual(unavailable.status, "not_applicable")
        self.assertIsNone(unavailable.recovery.fit)
        for bad in (
            {"mode": "corrected"},
            {"include_fields": True},
            {"log_ratios": (0, 0, 0.1, 0)},
        ):
            with self.assertRaises(ValidationError):
                RadiusRequest(
                    profile=req.profile.model_copy(update=bad), observations_v=req.observations_v
                )

    def test_fit_rejection_restarts_in_physics(self) -> None:
        req = RadiusRequest.model_validate_json((EXAMPLES / "fit-radii.json").read_text())
        profile = req.profile.model_copy(update={"mode": "solid"})
        with patch("battery.tools.cell.load_ensemble") as loader:
            result = fit_particle_radii(req.model_copy(update={"profile": profile}))
            loader.assert_not_called()
        self.assertEqual(result.recovery.used, "spme")
        self.assertEqual(result.recovery.fallback_reasons, ("outside_time_grid",))

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install API extra")
    def test_http(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        with TestClient(app) as client:
            for name, path in (("replay", "/v1/replays"), ("fit-radii", "/v1/fits/radii")):
                payload = json.loads((EXAMPLES / f"{name}.json").read_text())
                response = client.post(path, json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["status"], "success")
                self.assertEqual(client.post(path, json={}).status_code, 422)
