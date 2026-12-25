"""Synthetic Archive rows only. Real sample verification is opt-in via the example."""

import csv
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from battery.data.adapters.battery_archive import (
    ArchiveExport,
    BatteryArchiveSource,
    read_archive_csv,
)
from battery.data.adapters.parquet import LocalParquetRepository
from battery.data.repository import DatasetPreparationError
from battery.tools.mcp_server import call_mcp_tool
from battery.tools.runtime import build_default_registry
from examples.synthetic_cycling import write_synthetic_dataset

_CSV = b"""Test_Time (s),Cycle_Index,Current (A),Voltage (V),Environment_Temperature (C),Cell_Temperature (C),Charge_Capacity (Ah),Discharge_Capacity (Ah)
0,1.0,0,3,20,21,0,0
10,1.0,1,3.1,20,22,0,0
20,1.0,1,3.2,20,23,0.003,0
30,1.0,0,3.2,20,23,0.003,0
40,1.0,-1,3.1,20,22,0.003,0
50,1.0,-1,3,20,21,0.003,0.003
60,1.0,0,3,20,21,0.003,0.003
"""


class BatteryArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.raw = self.root / "private.csv"
        local = self.root / "local"
        write_synthetic_dataset(local)
        self.local = LocalParquetRepository(local)
        self.export = ArchiveExport(
            csv_path=self.raw,
            content_sha256=sha256(_CSV).hexdigest(),
            cell_id="fixture/a",
            study_url="https://example.org/study",
            test_summary="Fixture cycling",
            protocol_family="aging",
            current_sign="charging_positive",
        )

    def test_public_pin_and_offline_metadata(self) -> None:
        source = BatteryArchiveSource(self.cache)
        registry = build_default_registry(repo=self.local, remote=source)
        with patch("battery.data.adapters.battery_archive.urlopen") as fetch:
            entry = call_mcp_tool(registry, "list_datasets", {})["datasets"][-1]
            self.assertEqual(
                entry["dataset"]["upstream"]["cell_id"], "SNL_18650_LFP_15C_0-100_0.5-1C_a"
            )
            self.assertEqual(entry["status"], "remote")
            key = {"dataset_id": "battery-archive-snl-lfp", "revision": 1}
            fetch.return_value.__enter__.return_value.read.side_effect = [_CSV, b""]
            result = call_mcp_tool(registry, "prepare_dataset", key)
            self.assertIn("SHA-256", result["diagnostics"][0]["message"])
            fetch.assert_called_once_with(source.dataset.upstream.url, timeout=60)
            self.assertFalse(source.is_cached())

    def test_discover_prepare_analyze_and_replay(self) -> None:
        source = BatteryArchiveSource(self.cache, export=self.export)
        registry = build_default_registry(repo=self.local, remote=source)
        key = {"dataset_id": source.dataset.dataset_id, "revision": 1}
        selection = {"cell_ids": ["fixture/a"], "test_run_ids": [source.dataset.test_run_id]}
        (entry,) = call_mcp_tool(registry, "list_datasets", {"selection": selection})["datasets"]
        self.assertNotIn("private.csv", str(entry))
        self.assertEqual(entry["dataset"]["upstream"]["test_summary"], "Fixture cycling")
        self.assertFalse(self.cache.exists())
        missing = call_mcp_tool(registry, "prepare_dataset", key)
        self.assertEqual(missing["status"], "unavailable")
        self.assertNotIn("private.csv", str(missing))
        self.raw.write_bytes(_CSV)
        result = call_mcp_tool(
            registry,
            "analyze_cycle_capacity",
            {"dataset": key, "lens": "aging", "selection": selection},
        )
        self.assertEqual(result["status"], "success")
        self.assertAlmostEqual(result["cycles"][0]["metrics"]["discharge_capacity_ah"], 20 / 3600)
        self.raw.unlink()
        repo = BatteryArchiveSource(self.cache, export=self.export).prepare()
        (dataset,) = repo.list_datasets(cell_id="fixture/a")
        self.assertEqual(dataset.source.upstream.content_sha256, self.export.content_sha256)
        self.assertNotEqual(dataset.storage.content_sha256, self.export.content_sha256)
        self.assertEqual(
            call_mcp_tool(registry, "prepare_dataset", key)["dataset"],
            dataset.model_dump(mode="json"),
        )
        frame = repo.scan(dataset).collect()
        self.assertEqual(frame["current_ampere"].to_list(), [0, 1, 1, 0, -1, -1, 0])
        self.assertEqual(frame["ambient_temperature_celsius"][1], 20)
        self.assertEqual(frame["cell_temperature_celsius"][1], 22)
        self.assertEqual(frame["discharging_capacity_ah"][-1], 0.003)
        self.assertFalse(list(self.cache.rglob("*.csv")))
        next(self.cache.rglob("*.parquet")).write_bytes(b"broken")
        self.assertEqual(call_mcp_tool(registry, "prepare_dataset", key)["status"], "unavailable")

    def test_milli_units_opposite_sign_and_identity(self) -> None:
        raw = b"""Cycle_Index,Test_Time (ms),Voltage (mV),Current (mA),Charge_Capacity (mAh)
0,0,3000,-500,15
0,1000,3100,0,16
0,2000,2950,750,16
"""
        self.raw.write_bytes(raw)
        export = self.export.model_copy(
            update={
                "content_sha256": sha256(raw).hexdigest(),
                "current_sign": "discharging_positive",
            }
        )
        source = BatteryArchiveSource(self.cache, export=export)
        other = BatteryArchiveSource(
            self.cache, export=export.model_copy(update={"current_sign": "charging_positive"})
        )
        self.assertNotEqual(source.dataset.dataset_id, other.dataset.dataset_id)
        repo = source.prepare()
        frame = repo.scan(repo.list_datasets()[0]).collect()
        self.assertEqual(frame["test_time_second"].to_list(), [0, 1, 2])
        self.assertEqual(frame["current_ampere"].to_list(), [0.5, 0, -0.75])
        self.assertEqual(frame["voltage_volt"][1], 3.1)
        self.assertEqual(frame["charging_capacity_ah"][0], 0.015)

    def test_malformed_csv_diagnostics_keep_private_values_out_of_mcp(self) -> None:
        private = b"private-cell-note"
        for raw in (
            _CSV.replace(b"3.1", private),
            _CSV.replace(b"(A)", b"(" + private + b")"),
            _CSV.replace(b"Voltage (V)", private + b"x" * csv.field_size_limit()),
            _CSV.replace(b"Voltage (V)", b'"' + private),
            _CSV.replace(b"3.1", b"\xff" + private),
        ):
            with self.subTest(size=len(raw)):
                self.raw.write_bytes(raw)
                export = self.export.model_copy(update={"content_sha256": sha256(raw).hexdigest()})
                source = BatteryArchiveSource(self.cache, export=export)
                registry = build_default_registry(repo=self.local, remote=source)
                key = {"dataset_id": source.dataset.dataset_id, "revision": 1}
                result = call_mcp_tool(registry, "prepare_dataset", key)
                self.assertEqual(result["status"], "unavailable")
                self.assertEqual(result["diagnostics"][0]["code"], "dataset_preparation_failed")
                self.assertNotIn(private.decode(), str(result))
                self.assertNotIn(str(self.root), str(result))
                self.assertFalse(source.is_cached())

    def test_required_csv_values_cannot_be_blank_but_optional_channels_can(self) -> None:
        row = b"10,1.0,1,3.1,20,22,0,0"
        for index in range(4):
            with self.subTest(index=index):
                fields = row.split(b",")
                fields[index] = b""
                self.raw.write_bytes(_CSV.replace(row, b",".join(fields)))
                with self.assertRaises(ValueError):
                    read_archive_csv(self.raw, current_sign="charging_positive")
        self.raw.write_bytes(_CSV.replace(row, b"10,1.0,1,3.1,,,,"))
        frame = read_archive_csv(self.raw, current_sign="charging_positive")
        self.assertIsNone(frame["cell_temperature_celsius"][1])
        self.assertIsNone(frame["charging_capacity_ah"][1])

    def test_reject_bad_input_before_publication(self) -> None:
        for raw in (
            _CSV.replace(b"1.0,", b"1.5,"),
            _CSV.replace(b"(A)", b"(kA)"),
            _CSV.replace(b"10,1.0", b"70,1.0"),
            _CSV.replace(b"3.1", b"NaN"),
            _CSV.replace(b"Voltage (V)", b"Current (mA)"),
            b"Cycle_Index,Capacity\n1,1\n",
        ):
            with self.subTest(raw=raw[:70]):
                self.raw.write_bytes(raw)
                export = self.export.model_copy(update={"content_sha256": sha256(raw).hexdigest()})
                source = BatteryArchiveSource(self.cache, export=export)
                with self.assertRaises(DatasetPreparationError):
                    source.prepare()
                self.assertFalse(source.is_cached())
