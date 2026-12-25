"""Checkpoint state, units and parameter transfer across window boundaries."""

import importlib.util
import json
import unittest

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.ml.spme_dynamics import rollout
    from battery.ml.transport_stream import TransportState, Window, advance
    from battery.simulation.spme_operator import Cell, cell
    from battery.simulation.transport_parameters import PorousStack, TransportParameters
    from battery.tools.ensemble import load_transport
    from benchmarks.transport_stream import compare


@unittest.skipUnless(SIM, "install simulation extra")
class StreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TransportParameters(initial_soc=0.55)
        self.members = load_transport("spme_hybrid")[0]

    def test_uninterrupted_equivalence_at_pulse_reversal_and_one_step(self) -> None:
        current = np.zeros(241)
        current[:120] = -3
        current[141:200] = 2
        current[200:210] = -1
        t = np.arange(0, 1201, 5)
        cuts = [0, 1, 50, 120, 121, 141, 199, 200, 240]
        rows = []
        state = None
        for start, end in zip(cuts, cuts[1:], strict=False):
            window = Window(
                parameters=self.config,
                time_s=t[start : end + 1],
                current_a=current[start : end + 1],
                previous=state,
            )
            row = advance(window, self.members)
            state = TransportState.model_validate_json(row.state.model_dump_json())
            self.assertEqual(state.time_s, t[end])
            rows.append(row)
        solid, salt, voltage = rollout(cell(0.55, 25.0), current, self.members)
        np.testing.assert_array_equal(np.concatenate([r.time_s for r in rows]), t)
        np.testing.assert_array_equal(np.concatenate([r.current_a for r in rows]), current)
        np.testing.assert_allclose(
            np.concatenate([r.stoichiometry for r in rows]), solid, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            np.concatenate([r.salt_mol_m3 for r in rows], axis=1), 1000 * salt, atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            np.concatenate([r.voltage_v for r in rows], axis=1), voltage, atol=1e-10, rtol=0
        )
        # This profile makes an accidental reset at the seam visible.
        restarted = rollout(cell(0.55, 25.0), current[120:], self.members)[2]
        self.assertGreater(abs(restarted[:, 0] - voltage[:, 120]).mean(), 0.1)

    def test_bad_resume_fails_closed(self) -> None:
        packet = Window(parameters=self.config, time_s=[0, 300, 600], current_a=[0, -1, 0])
        checkpoint = advance(packet, self.members).state
        for change in (
            dict(time_s=(605, 610)),
            dict(time_s=(600, 606)),
            dict(time_s=(600, 1205)),
            dict(current_a=(1, 1)),
            dict(current_a=(0, -6)),
            dict(parameters=TransportParameters(initial_soc=0.54)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Window(
                    **(
                        dict(
                            parameters=self.config,
                            previous=checkpoint,
                            time_s=(600, 605),
                            current_a=(0, 1),
                        )
                        | change
                    )
                )
        resume = Window(
            parameters=self.config, previous=checkpoint, time_s=(600, 605), current_a=(0, 1)
        )
        with self.assertRaisesRegex(ValueError, "ensemble"):
            advance(resume, load_transport("spme_data")[0])
        bad = json.loads(checkpoint.model_dump_json())
        bad["filter_delays"][0] += 0.1
        with self.assertRaisesRegex(ValueError, "digest"):
            TransportState.model_validate(bad)
        with self.assertRaisesRegex(ValueError, "cutoffs"):
            advance(
                Window(
                    parameters=TransportParameters(initial_soc=0.7, temperature_c=35),
                    time_s=[0, 600],
                    current_a=[4, 4],
                ),
                self.members,
            )

    def test_parameterized_against_nonlinear_solver(self) -> None:
        changed = TransportParameters(
            initial_soc=0.55,
            temperature_c=25,
            log_ratios=(-0.2, 0.2, 0.1, -0.1),
            stack=PorousStack(
                negative_porosity=0.23,
                separator_porosity=0.48,
                positive_porosity=0.30,
                separator_thickness_m=16e-6,
            ),
        )
        model = Cell(0.55, 25.0, parameters=changed)
        self.assertFalse(np.allclose(model.solid_a, cell(0.55, 25.0).solid_a))
        self.assertFalse(np.allclose(model.a, cell(0.55, 25.0).a))
        metrics = compare(changed, np.sin(np.arange(245) / 10))
        self.assertEqual(metrics["packets"], 3)
        self.assertLess(metrics["voltage_rmse_mv"], 0.2)
        self.assertLess(metrics["salt_rmse_mol_m3"], 1)
        self.assertLess(metrics["max_inventory_drift_mol_m3"], 1e-6)
        for kwargs in (
            dict(negative_porosity=0.35),
            dict(separator_thickness_m=12),
            dict(positive_porosity=0),
        ):
            with self.assertRaises(ValueError):
                PorousStack(**kwargs)
        with self.assertRaises(ValueError):
            TransportParameters(initial_soc=0.5, log_ratios=(1, 0, 0, 0))
