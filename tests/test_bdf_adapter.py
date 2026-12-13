"""Check BDF normalization and the measured starter's import boundary."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl

from battery.data.adapters.bdf import scan_bdf_cycling
from battery.data.adapters.parquet import LocalParquetRepository
from battery.data.validation import (
    CURRENT_COLUMN,
    TIME_COLUMN,
    VOLTAGE_COLUMN,
    validate_cycling_data,
)
from examples.bda_starter import RELEASE_DOI, write_bda_starter

_CSV = (
    b"test_time_second,voltage_volt,current_ampere,cycle_count,step_type\n"
    b"0,3.70,0,1,Rest\n"
    b"0,3.68,-2,1,Discharge\n"
    b"0.1,3.67,-2,1,Discharge\n"
)
_FILES = (
    "faraday__lg-INR21700M50-2019-002__2019-06-02__rate__25degC__maccor.bdf.csv",
    "FZJ__INR21700__20250606__HPPC__25degC__Digatron.bdf.csv",
)


class BDFAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_csv_preserves_extra_columns_and_equal_elapsed_times(self) -> None:
        source = self.root / "input[1].bdf.csv"
        source.write_bytes(_CSV)
        scan = scan_bdf_cycling(source)
        self.assertEqual(validate_cycling_data(scan), 3)
        data = scan.collect()
        self.assertEqual(data.schema["cycle_count"], pl.Int32)
        self.assertEqual(data[TIME_COLUMN].to_list(), [0.0, 0.0, 0.1])
        self.assertEqual(data[CURRENT_COLUMN].to_list(), [0.0, -2.0, -2.0])
        self.assertEqual(data["step_type"].to_list(), ["Rest", "Discharge", "Discharge"])

    def test_parquet_normalizes_numeric_types_and_rejects_fractional_counters(self) -> None:
        source = self.root / "input.bdf.parquet"
        data = pl.DataFrame(
            {TIME_COLUMN: [0], VOLTAGE_COLUMN: [3.7], CURRENT_COLUMN: [0], "step_count": [1]}
        )
        data.write_parquet(source)
        normalized = scan_bdf_cycling(source).collect_schema()
        self.assertEqual(normalized[CURRENT_COLUMN], pl.Float64)
        self.assertEqual(normalized["step_count"], pl.Int32)

        data.with_columns(pl.lit(1.5).alias("step_count")).write_parquet(source)
        with self.assertRaisesRegex(ValueError, "step_count must have an integer dtype"):
            scan_bdf_cycling(source)

    def test_starter_verifies_checksums_and_registers_experimental_protocols(self) -> None:
        release = self.root / "release"
        release.mkdir()
        records = []
        for filename in _FILES:
            (release / filename).write_bytes(_CSV)
            records.append(
                {
                    "bdf_file": filename,
                    "bdf_sha256": sha256(_CSV).hexdigest(),
                    "rows": 3,
                    "provider": "Synthetic test input",
                    "notes": "BDF import test",
                }
            )
        manifest = {
            "artifact_record": {"doi": RELEASE_DOI},
            "license": "CC-BY-4.0",
            "datasets": records,
        }
        (release / "datasets.json").write_text(json.dumps(manifest), encoding="utf-8")
        destination = self.root / "repository"
        catalog = write_bda_starter(release, destination)
        self.assertEqual(len(catalog.datasets), 2)
        repo = LocalParquetRepository(destination)
        (protocol,) = repo.list_protocols(family="hppc")
        (run,) = repo.list_test_runs(protocol=protocol)
        (hppc,) = repo.list_datasets(protocol_family="hppc")
        self.assertEqual(repo.list_datasets(test_run_id=run.run_id), (hppc,))
        assert hppc.source.test_run_id is not None
        self.assertEqual(repo.get_test_run(hppc.source.test_run_id), run)
        self.assertIn("Hybrid pulse", protocol.recipe_summary)
        self.assertEqual(run.status, "unknown")
        self.assertIsNone(run.started_at)
        self.assertIsNone(run.instrument_id)
        self.assertEqual(hppc.origin, "experimental")
        self.assertEqual(repo.scan(hppc).collect().height, 3)
        self.assertIsNone(hppc.source.cell_id)
        receipt = json.loads((destination / "sources.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["datasets"][1]["source_sha256"], sha256(_CSV).hexdigest())
        self.assertEqual(receipt["datasets"][1]["output_sha256"], hppc.storage.content_sha256)
        self.assertEqual(receipt["datasets"][1]["test_run_id"], run.run_id)
        self.assertEqual(
            repo.list_test_runs(protocol=protocol.model_copy(update={"revision": 2})), ()
        )
        with self.assertRaises(FileExistsError):
            write_bda_starter(release, destination)
        (release / _FILES[1]).write_bytes(_CSV + b"\n")
        failed = self.root / "failed"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            write_bda_starter(release, failed)
        self.assertFalse(failed.exists())

    def test_verified_faraday_release_gets_new_charging_positive_revision(self) -> None:
        release = self.root / "release"
        release.mkdir()
        rate = (
            b"test_time_second,voltage_volt,current_ampere,step_count\n"
            b"0,4.1,0.5,7\n"
            b"1,4.0,0,8\n"
            b"2,4.2,1.5,9\n"
        )
        digest = sha256(rate).hexdigest()
        payloads = (rate, _CSV)
        records = []
        for filename, payload in zip(_FILES, payloads, strict=True):
            (release / filename).write_bytes(payload)
            records.append(
                {
                    "bdf_file": filename,
                    "bdf_sha256": sha256(payload).hexdigest(),
                    "rows": 3,
                    "provider": "Test input",
                    "notes": "Sign normalization fixture",
                }
            )
        (release / "datasets.json").write_text(
            json.dumps(
                {
                    "artifact_record": {"doi": RELEASE_DOI},
                    "license": "CC-BY-4.0",
                    "datasets": records,
                }
            ),
            encoding="utf-8",
        )
        destination = self.root / "corrected"
        with patch("examples.bda_starter.FARADAY_RATE_SHA256", digest):
            write_bda_starter(release, destination)
        repo = LocalParquetRepository(destination)
        self.assertEqual(
            repo.scan(repo.get_dataset("bda-faraday-rate", 2)).collect()[CURRENT_COLUMN].to_list(),
            [-0.5, 0.0, 1.5],
        )
        self.assertEqual(
            repo.scan(repo.get_dataset("bda-fzj-hppc", 1)).collect()[CURRENT_COLUMN].to_list(),
            [0.0, -2.0, -2.0],
        )
        receipt = json.loads((destination / "sources.json").read_text(encoding="utf-8"))
        self.assertIn("18986774", receipt["datasets"][0]["normalization"])
