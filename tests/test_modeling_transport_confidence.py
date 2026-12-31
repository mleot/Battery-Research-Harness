"""Regression checks for validation selection, marginal coverage and whole-drive fallback."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.ml.adaptive import Calibration, predict
    from battery.ml.confidence_study import drives, stress_drives
    from battery.ml.spme_dynamics import TIMES
    from battery.ml.transport_confidence import (
        Errors,
        conformal_gate,
        select,
        summarize,
        support_rejection,
    )
    from battery.tools.cell import TRANSPORT_EXAMPLE, predict_cell
    from battery.tools.transport_confidence import (
        EXAMPLE,
        POLICY_SHA256,
        ConfidenceRequest,
        ConfidenceResult,
        load_policy,
        predict_confident,
    )


@unittest.skipUnless(SIM, "install simulation extra")
class CalibrationStudyTests(unittest.TestCase):
    def test_selection_and_stable_ties(self) -> None:
        scores = {
            "spme_data": Errors(voltage_rmse_mv=0.001, salt_rmse_mol_m3=5),
            "spme_hybrid": Errors(voltage_rmse_mv=0.05, salt_rmse_mol_m3=1.5),
            "spme_physics": Errors(voltage_rmse_mv=0.15, salt_rmse_mol_m3=0.1),
        }
        self.assertEqual(
            select(scores),
            dict(voltage="spme_data", balanced="spme_hybrid", electrolyte="spme_physics"),
        )
        self.assertEqual(
            set(select(dict.fromkeys(scores, scores["spme_hybrid"])).values()), {"spme_physics"}
        )
        del scores["spme_hybrid"]
        with self.assertRaises(ValueError):
            select(scores)

    def test_finite_sample_rank_and_nonnegative_offset(self) -> None:
        spread = np.full(19, 0.5)
        # Rank ceil((19 + 1) * 0.9) = 18, so the 19th error is excluded.
        self.assertEqual(conformal_gate(spread, np.arange(1, 20)).offset_mv, 17.5)
        self.assertEqual(conformal_gate(spread, np.zeros(19)).offset_mv, 0.0)
        for bad in (np.ones(8), np.full(19, -1), np.full(19, np.nan)):
            with self.assertRaises(ValueError):
                conformal_gate(bad, bad)

    def test_unconditional_and_accepted_errors_are_separate(self) -> None:
        spread = np.array([0.01, 0.02, 0.10, 0.3])
        error = np.array([0.05, 0.16, 0.12, 0.2])
        gate = Calibration(count=79, spread_limit_mv=0.2, offset_mv=0.10)
        row = summarize(spread, error, gate, True)
        self.assertEqual(row["accepted"], 2)
        self.assertEqual(row["coverage"], 0.75)
        self.assertEqual(row["accepted_coverage"], 0.5)
        self.assertEqual(row["accepted_over_budget"], 1)
        self.assertEqual(row["accepted_missed_indicator"], 1)
        self.assertEqual(summarize(spread, error, gate, False)["accepted"], 3)
        none = summarize(spread, error, gate.model_copy(update={"spread_limit_mv": 0}), True)
        self.assertIsNone(none["accepted_coverage"])
        self.assertIsNone(none["accepted_rmse_mv"])

    def test_replay_frozen_policy_without_test_selection(self) -> None:
        record = Path(__file__).resolve().parents[1] / "docs/evidence/transport-confidence.json"
        report = json.loads(record.read_text())
        policy = load_policy()
        self.assertEqual(report["policy_sha256"], POLICY_SHA256)
        self.assertEqual(policy.model_dump(), report["policy"])
        self.assertEqual(select(policy.validation), policy.selected)
        unique = set()
        for name, split in report["splits"].items():
            generator = stress_drives if name == "stress" else drives
            reasons = []
            for p in generator(split["seed"], split["count"]):
                reasons.append(support_rejection(p.current_a, p.initial_soc, p.temperature_c))
                signature = p.current_a.tobytes()
                self.assertNotIn(signature, unique)
                unique.add(signature)
            if name in ("test", "stress"):
                self.assertEqual(reasons, report[name]["support_rejections"])
        for mode, frozen in policy.gates.items():
            raw = report["calibration"][mode]
            gate = conformal_gate(np.array(raw["spread_mv"]), np.array(raw["voltage_rmse_mv"]))
            self.assertEqual(gate, frozen)
            for sample in ("test", "stress"):
                result = report[sample]["results"][mode]
                support = np.array([r is None for r in report[sample]["support_rejections"]])
                for key, mask in (("calibrated", None), ("calibrated_with_support", support)):
                    replay = summarize(
                        np.array(result["spread_mv"]),
                        np.array(result["voltage_rmse_mv"]),
                        gate,
                        True,
                        mask,
                    )
                    for k, value in replay.items():
                        self.assertAlmostEqual(value, result["metrics"]["all"][key][k])
                self.assertEqual(replay["unsupported"], len(support) if sample == "stress" else 0)


@unittest.skipUnless(SIM, "install simulation extra")
class ConfidenceSDKTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = EXAMPLE.model_copy(update=dict(include_fields=True))

    def test_no_reference_solve_and_unchanged_default(self) -> None:
        with patch("battery.ml.adaptive.Simulator", side_effect=AssertionError("reference solve")):
            for objective in ("voltage", "electrolyte", "balanced"):
                result = predict_confident(
                    self.request.model_copy(update=dict(objective=objective))
                )
                self.assertEqual(result.status, "success")
                self.assertEqual(result.prediction.used, load_policy().selected[objective])
                self.assertEqual(result.prediction.uncertainty.calibration_count, 79)
                self.assertEqual(result.policy_sha256, POLICY_SHA256)
                self.assertIn("conformal", [c.paper_id for c in result.provenance.citations])
                self.assertEqual(
                    result, ConfidenceResult.model_validate_json(result.model_dump_json())
                )
        original = predict_cell(TRANSPORT_EXAMPLE)
        self.assertEqual(original.prediction.used, "spme_hybrid")
        self.assertEqual(original.prediction.uncertainty.calibration_count, 24)
        with self.assertRaises(ValidationError):
            ConfidenceRequest(**self.request.model_dump(), mode="spme_hybrid")

    def test_full_trajectory_and_fields_after_rejection(self) -> None:
        for update, reason in (
            (dict(error_budget_mv=0.0), "error_budget"),
            (dict(max_spread_mv=0.0), "ensemble_spread"),
            (dict(time_s=(0, 300), current_a=(0, -1)), "outside_calibration_horizon"),
            (dict(initial_soc=0.35), "outside_soc"),
            (dict(initial_soc=0.54), "outside_calibration_soc"),
            (dict(temperature_c=22), "outside_calibration_temperature"),
            (dict(current_a=(0, -0.9, -0.9, 0, 0, 0.9, 0.9, 0, 0)), "outside_calibration_peak"),
            (dict(current_a=(0, -4, -4, 0, 0, 4, 4, 0, 0)), "ensemble_spread"),
            # Sparse knots average to zero but their interpolated samples do not.
            (
                dict(time_s=(0, 5, 200, 205, 350, 355, 600), current_a=(0, -1, -1, 0, 0, 1, 1)),
                "outside_calibration_mean",
            ),
        ):
            req = self.request.model_copy(update=update)
            out = predict_confident(req)
            self.assertEqual(out.status, "partial")
            self.assertIn(reason, out.prediction.fallback_reasons)
            self.assertEqual(out.prediction.used, "spme")
            self.assertEqual([c.paper_id for c in out.provenance.citations], ["chen"])
            ref = predict(req.profile("spme"))
            np.testing.assert_allclose(out.prediction.voltage_v, ref.voltage_v)
            for k, field in ref.concentrations_mol_m3.items():
                np.testing.assert_allclose(out.prediction.concentrations_mol_m3[k], field)

    def test_sparse_inputs_use_the_dense_score(self) -> None:
        sparse = predict_confident(EXAMPLE).prediction
        dense = predict_confident(
            ConfidenceRequest(
                time_s=TIMES,
                current_a=np.interp(TIMES, EXAMPLE.time_s, EXAMPLE.current_a),
                initial_soc=EXAMPLE.initial_soc,
            )
        ).prediction
        self.assertEqual(sparse.uncertainty, dense.uncertainty)
        take = np.asarray(EXAMPLE.time_s, dtype=int) // 5
        np.testing.assert_allclose(sparse.voltage_v, np.array(dense.voltage_v)[take])

    def test_shift_restarts_every_drive_with_physics(self) -> None:
        with patch("battery.tools.transport_confidence.load_transport", side_effect=AssertionError):
            for row in stress_drives(81014, 32):
                out = predict_confident(
                    ConfidenceRequest(
                        time_s=TIMES,
                        current_a=row.current_a,
                        initial_soc=row.initial_soc,
                        temperature_c=row.temperature_c,
                    )
                )
                self.assertEqual(out.status, "partial")
                self.assertEqual(out.prediction.used, "spme")
                self.assertEqual(out.prediction.fallback_reasons, ("outside_calibration_peak",))

    def test_actual_dynamic_acceptance(self) -> None:
        accepted = 0
        for drive in drives(81013, 64):
            req = ConfidenceRequest(
                time_s=TIMES,
                current_a=drive.current_a,
                initial_soc=drive.initial_soc,
                temperature_c=drive.temperature_c,
            )
            result = predict_confident(req)
            self.assertIsNotNone(result.prediction)
            accepted += int(result.status == "success")
        self.assertEqual(accepted, 60)

    def test_corrupt_policy_or_weights_fail_closed(self) -> None:
        for target, reason in (
            ("battery.tools.transport_confidence.POLICY_SHA256", "policy_unavailable"),
            ("battery.tools.ensemble.TRANSPORT_SHA256", "ensemble_unavailable"),
        ):
            with patch(target, "altered"):
                out = predict_confident(self.request)
            self.assertEqual(out.prediction.used, "spme")
            self.assertEqual(out.prediction.fallback_reasons, (reason,))
            self.assertIsNone(out.weights_sha256)
        with patch("battery.tools.transport_confidence.predict", side_effect=RuntimeError("IDA")):
            result = predict_confident(self.request.model_copy(update=dict(initial_soc=0.35)))
            self.assertEqual(result.status, "not_applicable")
            self.assertIsNone(result.prediction)
