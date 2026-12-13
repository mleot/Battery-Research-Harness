"""Tests for MCP tool schema export, JSON dispatch, discovery tool, and FastMCP server wiring."""

import inspect
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from pydantic import ValidationError

from battery.data.adapters.parquet import LocalArtifactStore, LocalParquetRepository
from battery.tools.mcp_server import (
    call_mcp_tool,
    create_mcp_server,
    list_mcp_tools,
)
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import (
    DatasetCatalogResult,
    DCRRequest,
    DCRResult,
)
from examples.synthetic_cycling import write_synthetic_dataset
from examples.synthetic_database import write_synthetic_database


class MCPServerTests(unittest.TestCase):
    def test_list_and_call_mcp_tools_round_trip(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            artifacts_dir = Path(tmp) / "artifacts"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)
            store = LocalArtifactStore(artifacts_dir)

            registry = build_default_registry(repo=repo, artifact_store=store)
            tools = list_mcp_tools(registry)
            self.assertEqual(
                [t["name"] for t in tools],
                ["list_datasets", "analyze_dcr", "analyze_cycle_capacity", "prepare_dataset"],
            )
            for tool_def in tools:
                self.assertIn("inputSchema", tool_def)
                self.assertIn("outputSchema", tool_def)

            catalog_raw = call_mcp_tool(registry, "list_datasets", {})
            catalog = DatasetCatalogResult.model_validate(catalog_raw)
            self.assertEqual(catalog.total_count, 1)
            self.assertEqual(catalog.datasets[0].cell_id, "synthetic-cell")
            self.assertEqual(catalog.datasets[0].design_id, "synthetic-design")

            response = call_mcp_tool(
                registry,
                "analyze_dcr",
                {
                    "method": {"measurement_times_s": [10.0]},
                    "group_by": ["cell"],
                },
            )
            parsed = DCRResult.model_validate(response)
            self.assertEqual(parsed.status, "success")
            self.assertEqual(len(parsed.summaries), 1)
            assert parsed.summaries[0].median_resistance_ohm is not None
            self.assertAlmostEqual(parsed.summaries[0].median_resistance_ohm, 0.044787, places=5)
            self.assertEqual(len(parsed.artifacts), 1)

    def test_list_datasets_filters_multi_cell_catalog(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=2, aging_cycles=2)
            repo = LocalParquetRepository(root)
            registry = build_default_registry(repo=repo)

            raw = call_mcp_tool(
                registry,
                "list_datasets",
                {
                    "selection": {
                        "design_ids": ["suite-design-1"],
                        "protocol_family": "hppc",
                        "origin": "simulated",
                    }
                },
            )
            result = DatasetCatalogResult.model_validate(raw)
            self.assertEqual(result.total_count, 2)
            self.assertTrue(all(entry.design_id == "suite-design-1" for entry in result.datasets))
            self.assertTrue(all(entry.protocol_family == "hppc" for entry in result.datasets))

    def test_call_mcp_tool_rejects_invalid_arguments_and_unknown_tools(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)
            registry = build_default_registry(repo=repo)

            with self.assertRaises(ValidationError):
                call_mcp_tool(registry, "analyze_dcr", {"unknown_field": 123})
            with self.assertRaises(KeyError):
                call_mcp_tool(registry, "nonexistent_tool", {})

    def test_create_mcp_server_registers_all_registry_tools_with_flat_signatures(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)

            registered: dict[str, tuple[object, str]] = {}

            class _FakeFastMCP:
                def __init__(self, name: str) -> None:
                    self.name = name

                def add_tool(self, fn: object, *, name: str, description: str) -> None:
                    registered[name] = (fn, description)

                def run(self) -> None:
                    return None

            fake_mcp = ModuleType("mcp")
            fake_server = ModuleType("mcp.server")
            fake_fastmcp = ModuleType("mcp.server.fastmcp")
            fake_fastmcp.FastMCP = _FakeFastMCP  # type: ignore[attr-defined]

            with patch.dict(
                sys.modules,
                {
                    "mcp": fake_mcp,
                    "mcp.server": fake_server,
                    "mcp.server.fastmcp": fake_fastmcp,
                },
            ):
                server = create_mcp_server(repo=repo, name="test-battery")
                self.assertEqual(server.name, "test-battery")  # type: ignore[attr-defined]
                self.assertEqual(
                    set(registered.keys()),
                    {"list_datasets", "analyze_dcr", "analyze_cycle_capacity", "prepare_dataset"},
                )

                dcr_fn, _ = registered["analyze_dcr"]
                assert callable(dcr_fn)
                sig = inspect.signature(dcr_fn)
                self.assertEqual(list(sig.parameters.keys()), list(DCRRequest.model_fields.keys()))
                self.assertIs(sig.return_annotation, DCRResult)

                result = dcr_fn(method={"measurement_times_s": [10.0]}, group_by=["cell"])
                self.assertIsInstance(result, DCRResult)
                assert isinstance(result, DCRResult)
                self.assertEqual(result.status, "success")

    def test_create_mcp_server_validates_inputs_and_missing_sdk(self) -> None:
        with self.assertRaisesRegex(ValueError, "either registry or repo"):
            create_mcp_server()

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)

            with (
                patch.dict(
                    sys.modules,
                    {"mcp": None, "mcp.server": None, "mcp.server.fastmcp": None},
                ),
                self.assertRaisesRegex(ImportError, r"\.\[mcp\]"),
            ):
                create_mcp_server(repo=repo)


if __name__ == "__main__":
    unittest.main()
