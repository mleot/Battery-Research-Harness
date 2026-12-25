"""Regression cases for the rested-start measured residual and its evaluation split."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.domain.protocol import ProtocolProgram
    from battery.ml.measured_dynamics import (
        Drive,
        DynamicsCurve,
        DynamicsSpec,
        features,
        fit,
        predict,
        start,
    )
    from battery.simulation.calibration import FULL, CalibrationSpec, Discharge
    from benchmarks.measured_dynamics import compare


def program(times: tuple[float, ...], current: tuple[float, ...]) -> ProtocolProgram:
    return ProtocolProgram(protocol_id="test", revision=1, time_s=times, current_a=current)


def discharge(current_a: float, tail_v: float = 3.6) -> Discharge:
    times = np.arange(0, 2100, 60)
    # Independent analytic 60 s polarization response on a constant 4.1 V reference.
    v = 4.1 + current_a * (0.002 + 0.005 * (1 - np.exp(-times / 60)))
    v[times > 1200] = tail_v
    v[-1] = 2.5
    return Discharge(
        time_s=times,
        current_a=np.full_like(times, current_a, dtype=float),
        voltage_v=v,
        temperature_c=27,
        rested_voltage_v=4.18,
        rest_s=7200,
    )


def curve() -> DynamicsCurve:
    return DynamicsCurve(
        spec=DynamicsSpec(),
        cell_id="train",
        source_sha256="a" * 64,
        static_mohm=(10, 0),
        dynamic_mohm=(10, 0, 5, 0, 0, 0, 0, 0),
    )


@unittest.skipUnless(SIM, "install the simulation extra")
class MeasuredDynamicsTests(unittest.TestCase):
    def test_linear_ramp_partition_sign_rest_and_causality(self) -> None:
        spec = DynamicsSpec()
        times = (0, 6, 10, 18, 28)
        x = features(program(times, (0, 0.6, 1, 0, 0)), spec)
        np.testing.assert_array_equal(x[0], np.zeros(8))
        self.assertAlmostEqual(x[2, 2], np.exp(-1))
        self.assertAlmostEqual(x[2, 3], np.exp(-2) / 2.5)
        self.assertAlmostEqual(x[4, 2], x[3, 2] * np.exp(-1))
        np.testing.assert_allclose(features(program((0, 10), (0, 1)), spec)[1], x[2])
        np.testing.assert_allclose(features(program(times, (0, -0.6, -1, 0, 0)), spec), -x)
        other = features(program(times, (0, 0.6, 1, -2, 2)), spec)
        np.testing.assert_array_equal(x[:3], other[:3])

    def test_fit_recovers_dynamic_voltage_and_ignores_later_samples(self) -> None:
        spec = DynamicsSpec(ridge_a2=1e-12)
        train = CalibrationSpec(
            cell_id="synthetic", source_sha256="b" * 64, slow=discharge(-0.5), fast=discharge(-2.5)
        )
        with patch("battery.ml.measured_dynamics._physics", return_value=np.full(21, 4.1)):
            model = fit(train, spec)
            changed = train.model_copy(update={"slow": discharge(-0.5, 3.9)})
            self.assertEqual(model, fit(changed, spec))
            drive, target = start(train.fast)
            self.assertEqual(drive.program.time_s[-1], 1200)
            result = compare(model, drive, target)
            self.assertLess(result["dynamic"]["rmse_mv"], 1e-6)
            self.assertGreater(result["static"]["rmse_mv"], 2)
            with self.assertRaisesRegex(ValueError, "supported LG"):
                fit(train.model_copy(update={"slow": discharge(-0.4)}))

    def test_real_spme_signed_milliohm_voltage_readout(self) -> None:
        drive, _ = start(discharge(-0.5))
        result = predict(curve(), drive)
        self.assertEqual(result.extrapolation, ())
        self.assertAlmostEqual(result.static_v[0] - result.spme_v[0], -0.005)
        self.assertAlmostEqual(result.dynamic_v[0], result.static_v[0])
        self.assertAlmostEqual(result.dynamic_v[-1] - result.spme_v[-1], -0.0075)

    def test_unsupported_profile_requires_explicit_opt_in(self) -> None:
        drive = Drive(
            family="FZJ_INR21700",
            program=program((0, 10, 30), (0, -2, 0)),
            temperature_c=22,
            initial_soc=0.75,
        )
        with self.assertRaisesRegex(ValueError, "outside calibrated"):
            predict(curve(), drive)
        result = predict(curve(), drive, allow_extrapolation=True)
        self.assertEqual(
            result.extrapolation,
            ("cell_family", "initial_soc", "rest", "temperature", "duration", "load"),
        )
        self.assertEqual(result.dynamic_v[0], result.spme_v[0])
        self.assertLess(result.dynamic_v[-1], result.spme_v[-1])

    def test_lg_guards_short_profiles_sparse_sampling_and_rest(self) -> None:
        for duration, current, rest, reason in (
            (3, -0.5, 7200, "duration"),
            (61, -0.5, 7200, "sampling"),
            (60, -2.5, 3599, "rest"),
            (60, -2.5, None, "rest"),
        ):
            drive = Drive(
                program=program((0, duration), (current, current)),
                family="LG_M50",
                temperature_c=27,
                initial_soc=FULL,
                preceding_rest_s=rest,
            )
            self.assertEqual(drive.outside(), (reason,))
            with self.assertRaisesRegex(ValueError, reason):
                predict(curve(), drive)

    def test_bad_inputs_and_duplicate_cells_or_sources(self) -> None:
        for times in ((0, 2, 3), (2, 1, 3), (10, 10, 20), (1, 3, 1500)):
            with self.assertRaises(ValueError):
                DynamicsSpec(time_constants_s=times)
        with self.assertRaises(ValueError):
            DynamicsSpec(ridge_a2=float("nan"))
        for cell, digest in (("TRAIN", "b" * 64), ("new", "A" * 64)):
            with self.assertRaisesRegex(ValueError, "reused"):
                curve().check_holdout(cell, digest)
        for duration, current in ((1201, -0.5), (100, -3.1)):
            with self.assertRaisesRegex(ValueError, "at most"):
                Drive(
                    program=program((0, duration), (current, current)),
                    family="LG_M50",
                    temperature_c=27,
                    initial_soc=FULL,
                )


class EvidenceTests(unittest.TestCase):
    def test_measured_split_and_unpooled_external_result(self) -> None:
        path = Path(__file__).resolve().parents[1] / "docs/evidence/measured-dynamics.json"
        evidence = json.loads(path.read_text())
        self.assertEqual(evidence["curve"]["source_sha256"], evidence["source_sha256"]["02"])
        self.assertEqual(len(set(evidence["source_sha256"].values())), 3)
        rows = evidence["held_out"]
        self.assertEqual(
            [(r["cell"], r["step"]) for r in rows], [("03", 7), ("03", 12), ("04", 7), ("04", 12)]
        )
        for row in rows:
            self.assertFalse(row["extrapolation"])
            for method in ("spme", "static", "prior"):
                self.assertEqual(row["dynamic"]["count"], row[method]["count"])
                threshold = 1 if method == "prior" else 0.9
                self.assertLess(row["dynamic"]["rmse_mv"], threshold * row[method]["rmse_mv"])
        external = evidence["external"]["windows"]
        self.assertEqual(len(external), 6)
        for row in external:
            self.assertIn("cell_family", row["extrapolation"])
            self.assertGreater(row["dynamic"]["rmse_mv"], row["spme"]["rmse_mv"])
