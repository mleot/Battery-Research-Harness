"""Exercise pinned-source preparation, metadata discovery and lazy capacity through MCP."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch

from battery.data.adapters.bda import BdaFaradaySource
from battery.data.adapters.parquet import LocalParquetRepository
from battery.tools.mcp_server import call_mcp_tool
from battery.tools.runtime import build_default_registry
from examples.synthetic_cycling import write_synthetic_dataset

_CSV = b"""test_time_second,voltage_volt,current_ampere,cycle_count,step_count
0,4.2,0,2,6
10,4.15,0.5,2,7
40,4,0.5,2,7
70,3.9,0.5,2,7
80,3.9,0,2,8
90,4,1.5,2,9
120,4.2,1.5,2,9
130,4.2,0,2,11
"""
_SOURCE_HASH = sha256(_CSV).hexdigest()
_KEY = {"dataset_id": "bda-faraday-rate", "revision": 2}
_CAPACITY = {"lens": "rate_capability", "dataset": _KEY, "nominal_capacity_ah": 5.0}


def _download_fixture(url: str, path: Path) -> None:
    path.write_bytes(_CSV)


class RemoteBdaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "cache"
        local = self.root / "local"
        self.local = write_synthetic_dataset(local)
        self.repo = LocalParquetRepository(local)
        self.download = Mock(side_effect=_download_fixture)
        self.enterContext(patch("battery.data.adapters.bda.FARADAY_RATE_SHA256", _SOURCE_HASH))
        self.enterContext(patch("battery.data.adapters.bda._FARADAY_ROW_COUNT", 8))
        self.remote = BdaFaradaySource(self.cache, download=self.download)
        self.registry = build_default_registry(repo=self.repo, remote=self.remote)

    def test_discovery_and_incompatible_selections_do_not_fetch(self) -> None:
        catalog = call_mcp_tool(self.registry, "list_datasets", {})
        self.assertEqual(catalog["total_count"], 2)
        local, remote = catalog["datasets"]
        self.assertEqual(local["dataset"], self.local.model_dump(mode="json"))
        self.assertEqual(remote["dataset"]["dataset_id"], _KEY["dataset_id"])
        self.assertEqual(remote["dataset"]["revision"], _KEY["revision"])
        self.assertEqual(remote["status"], "remote")
        self.assertNotIn("storage", remote["dataset"])

        broad = call_mcp_tool(self.registry, "analyze_cycle_capacity", {"lens": "rate_capability"})
        self.assertEqual(broad["status"], "not_applicable")
        for selection in (
            {"origin": "simulated"},
            {"test_run_ids": ["different"]},
            {"cell_ids": ["different"]},
            {"design_ids": ["different"]},
        ):
            result = call_mcp_tool(
                self.registry, "analyze_cycle_capacity", {**_CAPACITY, "selection": selection}
            )
            self.assertEqual(result["status"], "not_applicable")
        unknown = call_mcp_tool(
            self.registry,
            "analyze_cycle_capacity",
            {**_CAPACITY, "dataset": {**_KEY, "revision": 1}},
        )
        self.assertEqual(unknown["status"], "not_applicable")
        missing = call_mcp_tool(self.registry, "prepare_dataset", {**_KEY, "revision": 1})
        self.assertEqual(missing["status"], "not_found")
        self.download.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_capacity_fetches_cold_and_uses_same_verified_revision_offline(self) -> None:
        cold = call_mcp_tool(self.registry, "analyze_cycle_capacity", _CAPACITY)
        self.assertEqual(cold["status"], "success")
        self.download.assert_called_once()
        row = cold["cycles"][0]
        self.assertAlmostEqual(row["metrics"]["discharge_capacity_ah"], 70 * 0.5 / 3600)
        self.assertAlmostEqual(row["metrics"]["charge_capacity_ah"], 40 * 1.5 / 3600)
        dataset = cold["provenance"]["input_datasets"][0]
        self.assertEqual(dataset["source"]["upstream"]["content_sha256"], _SOURCE_HASH)
        self.assertNotEqual(dataset["storage"]["content_sha256"], _SOURCE_HASH)

        offline_download = Mock(side_effect=AssertionError("unexpected network call"))
        source = BdaFaradaySource(self.cache, download=offline_download)
        offline = build_default_registry(repo=self.repo, remote=source)
        self.assertEqual(
            call_mcp_tool(offline, "list_datasets", {})["datasets"][1]["status"], "cached"
        )
        prepared = call_mcp_tool(offline, "prepare_dataset", _KEY)
        self.assertEqual(prepared, {"status": "ready", "dataset": dataset, "diagnostics": []})
        warm = call_mcp_tool(offline, "analyze_cycle_capacity", _CAPACITY)
        self.assertEqual(warm["cycles"], cold["cycles"])
        self.assertEqual(warm["provenance"]["input_datasets"], [dataset])
        offline_download.assert_not_called()

    def test_changed_source_fails_without_publishing_and_retry_succeeds(self) -> None:
        self.download.side_effect = lambda url, path: path.write_bytes(_CSV + b"modified")
        failed = call_mcp_tool(self.registry, "prepare_dataset", _KEY)
        self.assertEqual(failed["status"], "unavailable")
        self.assertIn("SHA-256", failed["diagnostics"][0]["message"])
        self.assertEqual(list(self.cache.iterdir()), [])
        self.download.side_effect = _download_fixture
        self.assertEqual(call_mcp_tool(self.registry, "prepare_dataset", _KEY)["status"], "ready")
        self.assertEqual(self.download.call_count, 2)

        artifact = next(self.cache.rglob("*.parquet"))
        artifact.write_bytes(b"corrupt")
        failed = call_mcp_tool(self.registry, "analyze_cycle_capacity", _CAPACITY)
        self.assertEqual(failed["status"], "not_applicable")
        self.assertEqual(failed["diagnostics"][0]["code"], "dataset_preparation_failed")
        self.assertIn("SHA-256", failed["diagnostics"][0]["message"])
        self.assertEqual(self.download.call_count, 2)

    def test_concurrent_preparations_publish_one_complete_artifact(self) -> None:
        barrier = Barrier(2, timeout=5)

        def download(url: str, path: Path) -> None:
            _download_fixture(url, path)
            barrier.wait()

        sources = [BdaFaradaySource(self.cache, download=download) for _ in range(2)]
        with ThreadPoolExecutor(2) as executor:
            results = list(executor.map(lambda source: source.prepare(), sources))
        self.assertEqual(results[0].get_dataset(**_KEY), results[1].get_dataset(**_KEY))
        self.assertEqual(len(list(self.cache.iterdir())), 1)

    def test_exact_local_revision_takes_precedence_over_duplicate_remote(self) -> None:
        local = self.remote.prepare()
        disabled = Mock(side_effect=AssertionError("unexpected network call"))
        registry = build_default_registry(
            repo=local, remote=BdaFaradaySource(self.root / "new-cache", download=disabled)
        )
        catalog = call_mcp_tool(registry, "list_datasets", {})
        self.assertEqual(catalog["total_count"], 1)
        self.assertIn("storage", catalog["datasets"][0]["dataset"])
        self.assertEqual(call_mcp_tool(registry, "prepare_dataset", _KEY)["status"], "ready")
        self.assertEqual(
            call_mcp_tool(registry, "analyze_cycle_capacity", _CAPACITY)["status"], "success"
        )
        disabled.assert_not_called()
