"""Causality, assimilation and holdout checks for finite-bank state estimation."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.ml.field_constraints import Geometry
    from battery.ml.online_state import Forecast, Observer, ObserverState, errors, observe
    from battery.ml.transport_stream import Window, advance
    from battery.simulation.transport_parameters import TransportParameters
    from battery.tools.ensemble import load_transport
    from benchmarks.online_state import SPEC, stream


@unittest.skipUnless(SIM, "install simulation extra")
class OnlineStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.members, _, self.digest = load_transport("spme_hybrid")
        self.spec = Observer(
            hypotheses=(
                TransportParameters(initial_soc=0.51),
                TransportParameters(initial_soc=0.59),
            )
        )

    def test_observation_changes_only_posterior_and_future(self) -> None:
        t = (0, 5, 30)
        current = (0, -2.5, -2.5)
        direct = [
            advance(Window(parameters=p, time_s=t, current_a=current), self.members)
            for p in self.spec.hypotheses
        ]
        with patch("battery.simulation.solver.Simulator.solve", side_effect=AssertionError):
            updates = [
                observe(
                    self.spec,
                    t,
                    current,
                    self.members,
                    end_voltage_v=float(d.voltage_v.mean(axis=0)[-1]),
                )
                for d in direct
            ]
        low, high = updates
        np.testing.assert_array_equal(low.forecast.voltage_v, high.forecast.voltage_v)
        np.testing.assert_array_equal(low.forecast.stoichiometry, high.forecast.stoichiometry)
        for i, row in enumerate(updates):
            self.assertEqual(row.observation, "assimilated")
            self.assertGreater(row.state.probabilities()[i], 0.9999)
            np.testing.assert_allclose(row.posterior_stoichiometry, direct[i].stoichiometry[-1])
            restored = ObserverState.model_validate_json(row.state.model_dump_json())
            self.assertEqual(restored, row.state)
            future = observe(self.spec, (30, 90), (-2.5, 1), self.members, previous=restored)
            self.assertEqual(future.state.log_weights, restored.log_weights)
            self.assertEqual(future.observation, "missing")
            self.assertEqual(future.time_s[0], 35)
            full = advance(
                Window(
                    parameters=self.spec.hypotheses[i], time_s=(*t, 90), current_a=(*current, 1)
                ),
                self.members,
            )
            take = full.time_s > 30
            np.testing.assert_allclose(
                future.forecast.voltage_v, full.voltage_v.mean(0)[take], atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                future.forecast.stoichiometry, full.stoichiometry[take], atol=1e-10, rtol=0
            )

    def test_rejected_observation_carries_every_candidate(self) -> None:
        first = observe(self.spec, (0, 30), (0, -1), self.members)
        args = self.spec, (30, 60), (-1, 0), self.members
        rejected = observe(*args, end_voltage_v=2.6, previous=first.state)
        no_reading = observe(*args, previous=first.state)
        self.assertEqual(rejected.observation, "rejected")
        self.assertEqual(rejected.state, no_reading.state)
        self.assertTrue(all(c.time_s == 60 for c in rejected.state.checkpoints))
        for invalid in (2.4, 4.21, np.nan):
            with self.assertRaises(ValueError):
                observe(*args, end_voltage_v=invalid, previous=first.state)
        with self.assertRaises(ValueError):
            observe(self.spec, (30, 60), (1, 0), self.members, previous=first.state)
        with self.assertRaisesRegex(ValueError, "ensemble"):
            observe(
                self.spec, (30, 60), (-1, 0), load_transport("spme_data")[0], previous=first.state
            )

    def test_prior_noise_and_checkpoint_validation(self) -> None:
        bank = self.spec.hypotheses
        with self.assertRaises(ValueError):
            Observer(hypotheses=(bank[0], bank[0]))
        for invalid in (0, float("inf"), 51):
            with self.assertRaises(ValueError):
                Observer(hypotheses=bank, sensor_sigma_mv=invalid)
        state = observe(self.spec, (0, 5), (0, 0), self.members).state
        for change in (
            dict(checkpoints=state.checkpoints[::-1]),
            dict(log_weights=(0, 1)),
            dict(log_weights=(0,)),
        ):
            with self.assertRaises(ValueError):
                ObserverState.model_validate(state.model_dump() | change)
        with self.assertRaisesRegex(ValueError, "settings"):
            observe(
                Observer(hypotheses=bank, sensor_sigma_mv=4),
                (5, 10),
                (0, 0),
                self.members,
                previous=state,
            )

    def test_units_and_surface_nodes(self) -> None:
        z = np.zeros((3, 12))
        z[:, [5, 11]] = (0.3, 0.6)
        surface = z[:, [5, 11]] * Geometry.chen().maximum_mol_m3
        forecast = Forecast(np.full(3, 3.601), z)
        result = errors(forecast, np.full(3, 3.6), surface + (25, -50))
        self.assertAlmostEqual(result["voltage_rmse_mv"], 1)
        self.assertAlmostEqual(result["negative_surface_rmse_mol_m3"], 25)
        self.assertAlmostEqual(result["positive_surface_rmse_mol_m3"], 50)
        with self.assertRaises(ValueError):
            errors(forecast, np.full(2, 3.6), surface)

    def test_prospective_record_and_sensor_bias(self) -> None:
        path = Path(__file__).resolve().parents[1] / "docs/evidence/online-state.json"
        report = json.loads(path.read_text())
        self.assertEqual(report["weights_sha256"], self.digest)
        self.assertEqual(report["observer"], SPEC.model_dump(mode="json"))
        example = report["cases"][0]
        self.assertEqual(example["history"][-1]["time_s"], 600)
        future = example["holdout"]
        self.assertEqual(future["time_s"], list(range(605, 1201, 5)))
        for arm, score in example["scores"].items():
            delta = np.array(future[f"{arm}_v"]) - future["target_v"]
            self.assertAlmostEqual(1000 * np.sqrt(np.mean(delta**2)), score["voltage_rmse_mv"])
        with self.assertRaisesRegex(ValueError, "endpoint"):
            stream(np.zeros(241), np.zeros(21), self.members)
        biased = next(r for r in report["cases"] if r["case"] == "biased")["scores"]
        self.assertGreater(
            biased["filtered"]["voltage_rmse_mv"], biased["open_loop"]["voltage_rmse_mv"]
        )
