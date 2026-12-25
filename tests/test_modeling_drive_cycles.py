"""Whole-cell validation and source integrity for the TU Berlin drive study."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.domain.protocol import ProtocolProgram
    from battery.ml.drive_cycles import DriveMeasurement, DriveStart, fit_drives, predict_holdout
    from battery.ml.measured_dynamics import DEFAULT_SPEC, DynamicsSpec, features
    from battery.ml.replay import VoltageSamples
    from benchmarks.drive_cycles import PARTS, extract, verified_range


def synthetic(index: int, peak: float) -> DriveMeasurement:
    t = np.arange(3001) / 10
    i = np.where((t % (30 + index)) < 12, -peak, 0)
    i[0] = 0
    program = ProtocolProgram(protocol_id=f"profile-{index}", revision=1, time_s=t, current_a=i)
    drive = DriveStart(
        cell="NMC063" if index < 4 else "NMC068",
        family="LG_M50LT",
        ambient_c=25,
        preceding_rest_s=7200,
        source_sha256=f"{index:064x}",
        program=program,
    )
    v = 4.1 + (-20 + 2 * i + 6 * features(program, DEFAULT_SPEC)[:, 2]) / 1000
    return DriveMeasurement(drive=drive, observed=VoltageSamples(time_s=t, voltage_v=v))


@unittest.skipUnless(SIM, "install simulation extra")
class DriveTests(unittest.TestCase):
    def test_recover_dynamic_label_and_refuse_source_overlap(self) -> None:
        train = tuple(synthetic(i, i + 1) for i in range(4))
        test = synthetic(4, 2.5)
        with patch("battery.ml.drive_cycles._nominal", return_value=np.full(3001, 4.1)):
            fitted = fit_drives(train, DynamicsSpec(ridge_a2=1e-12))
            prediction = predict_holdout(fitted, test.drive)
            np.testing.assert_allclose(
                prediction.dynamic_v, test.observed.voltage_v, rtol=0, atol=1e-8
            )
            self.assertAlmostEqual(fitted.dynamic_offset_mv, -20, places=5)
            self.assertGreater(
                np.std(np.subtract(prediction.static_v, prediction.dynamic_v)), 0.001
            )
            for update in (
                {"cell": "NMC063"},
                {"source_sha256": fitted.sources[0]},
                {"program": train[0].drive.program},
            ):
                with self.assertRaisesRegex(ValueError, "reused"):
                    predict_holdout(fitted, test.drive.model_copy(update=update))
            above = synthetic(5, 4.001).drive
            with self.assertRaisesRegex(ValueError, "peak"):
                predict_holdout(fitted, above)
            self.assertTrue(
                predict_holdout(fitted, above, allow_peak_extrapolation=True).above_training_peak
            )
        with self.assertRaisesRegex(ValueError, "single cell"):
            fit_drives((*train[:3], test))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fit_drives((*train[:3], train[0]))

    def test_adapter_onset_sign_idle_charge_and_alignment(self) -> None:
        raw = (
            "Time,Current,Voltage\n"
            + "".join(f"{j / 10},{0 if j <= 20 else -1},4.1\n" for j in range(3022))
        ).encode()
        row, start = extract(raw, "NMC063", "1_BCDC")
        self.assertEqual(start, 2)
        self.assertEqual(row.drive.program.current_a[:2], (0, -1))
        self.assertEqual(row.observed.time_s[-1], 300)
        with self.assertRaisesRegex(ValueError, "assignment"):
            extract(raw, "NMC069", "1_BCDC")
        with self.assertRaisesRegex(ValueError, "non-idle"):
            extract(raw.replace(b"0.3,0,", b"0.3,1,"), "NMC063", "1_BCDC")
        with self.assertRaisesRegex(ValueError, "no regeneration"):
            extract(raw.replace(b"4.3,-1,", b"4.3,1,"), "NMC063", "1_BCDC")
        with self.assertRaisesRegex(ValueError, "without gaps"):
            extract(raw.replace(b"4.3,-1,4.1\n", b"", 1), "NMC063", "1_BCDC")
        with self.assertRaisesRegex(ValueError, "grids"):
            DriveMeasurement(
                drive=row.drive, observed=VoltageSamples(time_s=(0, 1), voltage_v=(4, 4))
            )
        for change in ({"ambient_c": 15}, {"family": "LG_M50"}, {"preceding_rest_s": 0}):
            with self.assertRaises(ValueError):
                DriveStart.model_validate({**row.drive.model_dump(), **change})

    def test_reject_bad_archive_before_zip_or_download(self) -> None:
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            name, start, stop, _ = PARTS[1]
            (cache / name).write_bytes(bytes(stop - start))
            with self.assertRaisesRegex(ValueError, "digest"):
                verified_range(cache, PARTS[1], False)
            with patch("benchmarks.drive_cycles.urlopen") as fetch:
                fetch.return_value.__enter__.return_value.status = 200
                with self.assertRaisesRegex(ValueError, "archive range"):
                    verified_range(cache, PARTS[0], True)
                self.assertFalse((cache / PARTS[0][0]).exists())


class DriveEvidenceTests(unittest.TestCase):
    def test_two_wholly_unseen_cells_and_mixed_outcome(self) -> None:
        path = Path(__file__).resolve().parents[1] / "docs/evidence/drive-cycles.json"
        report = json.loads(path.read_text())
        training = report["fitted"]
        rows = report["held_out"]
        self.assertEqual(training["cell"], "NMC063")
        self.assertEqual([r["cell"] for r in rows], ["NMC068"] * 4 + ["NMC069"] * 4)
        self.assertEqual(len(set(training["sources"] + [r["source_sha256"] for r in rows])), 12)
        self.assertEqual(len(set(training["profiles"] + [r["profile"] for r in rows])), 12)
        for row in rows:
            self.assertEqual(
                {row[m]["count"] for m in ("spme", "bias_only", "static", "dynamic")}, {3300}
            )
            improves = row["dynamic"]["rmse_mv"] <= 0.9 * min(
                row[m]["rmse_mv"] for m in ("spme", "static")
            )
            self.assertEqual(row["passes"], improves and row["peak_a"] <= training["peak_a"])
        self.assertEqual(sum(r["passes"] for r in rows), 4)
        self.assertFalse(report["passes_all_profiles"])
