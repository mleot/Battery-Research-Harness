"""Numerical guards for the opt-in thermal SPMe and its aging controls."""

import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np
    import pybamm
    from scipy.integrate import trapezoid

    from battery.simulation.solver import SimulationError, pybamm_current_a
    from battery.simulation.thermal_aging import ThermalStudy, _inventory, run_thermal


@unittest.skipUnless(SIM, "install simulation extra")
class ThermalTests(unittest.TestCase):
    def test_pulses_keep_charge_and_mechanics_matched(self) -> None:
        before = ThermalStudy(thermal="isothermal", mechanisms="none")
        after = ThermalStudy(thermal="lumped", mechanisms="coupled")
        self.assertEqual(before.protocol(), after.protocol())
        p = before.protocol()
        self.assertEqual(p.current_a[:9], (0, -5, -5, 0, 0, 5, 5, 0, 0))
        np.testing.assert_array_equal(pybamm_current_a(p), -np.array(p.current_a))
        self.assertEqual(trapezoid(p.current_a, p.time_s), 0)
        self.assertEqual(trapezoid(np.abs(p.current_a), p.time_s), 3 * 2 * 605 * 5)
        for name in ("particle mechanics", "stress-induced diffusion"):
            self.assertEqual(before.options()[name], after.options()[name])

    def test_live_isothermal_and_coupled_mass_energy(self) -> None:
        control = run_thermal(ThermalStudy(thermal="isothermal", mechanisms="none", pairs=1))
        self.assertIsNone(control.heat)
        self.assertAlmostEqual(control.temperature_peak_c, 25)
        self.assertAlmostEqual(
            control.history[0].active_lithium_mol, control.history[-1].active_lithium_mol, places=10
        )
        r = run_thermal(ThermalStudy(thermal="lumped", mechanisms="coupled", pairs=1))
        self.assertAlmostEqual(r.throughput_ah, control.throughput_ah)
        self.assertAlmostEqual(r.temperature_peak_c, 34.37, delta=0.03)
        start, end = r.history
        self.assertEqual((start.time_s, end.time_s), (0, 1800))
        self.assertGreater(end.temperature_c, 25)
        self.assertLess(end.temperature_c, r.temperature_peak_c)
        heat = r.heat
        self.assertGreater(heat.to_ambient_j, 0)
        self.assertAlmostEqual(
            heat.capacity_j_k * (end.temperature_c - 25), heat.stored_j, places=7
        )
        self.assertAlmostEqual(heat.generated_j - heat.to_ambient_j, heat.stored_j, delta=0.05)
        self.assertGreater(r.peak_plated_umol, end.plated_umol)
        pools = (end.sei_umol, end.plated_umol, end.dead_umol, end.inactive_material_umol)
        self.assertGreater(min(pools), 0)
        self.assertAlmostEqual(
            1e6 * (start.active_lithium_mol - end.active_lithium_mol), sum(pools), places=5
        )
        self.assertGreater(min(end.negative_lam_pct, end.positive_lam_pct), 0)

    def test_unsupported_cases_and_incomplete_solves_stop(self) -> None:
        for update in (
            {"pairs": 0},
            {"mechanisms": "cracking"},
            {"heat_transfer_w_m2_k": 20},
            {"ambient_c": -10},
        ):
            with self.assertRaises(ValueError):
                ThermalStudy.model_validate(
                    {"thermal": "isothermal", "mechanisms": "none", **update}
                )
        s = ThermalStudy(thermal="lumped", mechanisms="coupled")
        with (
            patch.object(pybamm, "__version__", "different"),
            self.assertRaisesRegex(SimulationError, "version"),
        ):
            run_thermal(s)
        with (
            # Initial stoichiometry has its own inner solve. Only simulate a pulse cutoff.
            patch.object(pybamm.ParameterValues, "set_initial_state"),
            patch.object(
                pybamm.Simulation, "solve", return_value=SimpleNamespace(termination="cutoff")
            ),
            self.assertRaisesRegex(SimulationError, "cutoff"),
        ):
            run_thermal(s)

    def test_inconsistent_plating_is_rejected_even_when_total_balances(self) -> None:
        # Total loss = 2 µmol SEI + 3 µmol plating including 1 µmol dead + 1 µmol LAM.
        # Reporting 3 µmol as still-plated metal double counts the dead fraction.
        values = {
            "Total lithium [mol]": -6,
            "Total lithium lost [mol]": 6,
            "Loss of lithium to negative SEI [mol]": 2,
            "Loss of lithium to negative lithium plating [mol]": 3,
            "Volume-averaged negative dead lithium concentration [mol.m-3]": 1,
            "Volume-averaged negative lithium plating concentration [mol.m-3]": 3,
            "Loss of lithium due to loss of active material in negative electrode [mol]": 1,
            "Loss of lithium due to loss of active material in positive electrode [mol]": 0,
            "Total lithium lost to side reactions [mol]": 5,
        }
        solution = {
            name: SimpleNamespace(entries=np.array([0, value * 1e-6]))
            for name, value in values.items()
        }
        with self.assertRaisesRegex(SimulationError, "inventory"):
            _inventory(solution, 1.0, np.array([0, 1]), False)


class ControlledStudyTests(unittest.TestCase):
    def test_dashboard_matches_ledger_and_current_grid(self) -> None:
        root = Path(__file__).resolve().parents[1] / "docs/evidence"
        ledger = json.loads((root / "thermal-aging.json").read_text())
        chart = json.loads((root / "thermal-dashboard.json").read_text())
        self.assertEqual(chart["method_sha256"], ledger["method_sha256"])
        self.assertTrue(chart["simulated"])
        times = chart["time_s"]
        self.assertEqual(times, sorted(set(times)))
        self.assertEqual(len(chart["cases"]), 7)
        current = dict(zip(times, chart["current_a"], strict=True))
        self.assertEqual(
            [current[t] for t in ledger["protocol"]["time_s"]], ledger["protocol"]["current_a"]
        )
        for key, case in chart["cases"].items():
            self.assertLess(case["max_pool_error_mol"], 1e-9)
            expected = ledger["runs"][key]
            self.assertEqual(case["heat"], expected["heat"])
            for point in expected["history"]:
                for signal, value in point.items():
                    if signal == "time_s":
                        continue
                    if value is None:
                        self.assertIsNone(case[signal])
                    else:
                        self.assertEqual(len(case[signal]), len(times))
                        self.assertAlmostEqual(
                            case[signal][times.index(point["time_s"])], value, delta=1e-6
                        )

    def test_evidence_is_matched_and_refined(self) -> None:
        data = json.loads(
            (Path(__file__).resolve().parents[1] / "docs/evidence/thermal-aging.json").read_text()
        )
        self.assertTrue(data["simulated"])
        runs = data["runs"]
        self.assertEqual(len(runs), 9)
        for row in runs.values():
            self.assertAlmostEqual(row["throughput_ah"], 5.0416666667)
            self.assertLess(row["max_inventory_error_mol"], 1e-8)
            self.assertEqual([v["time_s"] for v in row["history"]], [0, 1800, 3600, 5400])
        self.assertEqual(runs["lumped"]["history"][-1]["sei_umol"], 0)
        self.assertEqual(runs["lumped_sei"]["peak_plated_umol"], 0)
        self.assertEqual(runs["lumped_sei_plating"]["history"][-1]["negative_lam_pct"], 0)
        full = runs["lumped_coupled"]
        cooler = runs["lumped_stronger_cooling"]
        self.assertLess(cooler["temperature_peak_c"], full["temperature_peak_c"])
        self.assertGreater(cooler["history"][-1]["plated_umol"], full["history"][-1]["plated_umol"])
        self.assertLess(
            abs(runs["lumped_finer_sampling"]["heat"]["residual_j"]),
            0.35 * abs(full["heat"]["residual_j"]),
        )
        self.assertAlmostEqual(
            full["temperature_peak_c"],
            runs["lumped_finer_particles"]["temperature_peak_c"],
            delta=0.01,
        )
