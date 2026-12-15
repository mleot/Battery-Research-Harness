"""Tests for MCP tool schema export, JSON dispatch, discovery tool, and MCPServer wiring."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from pydantic import BaseModel, ValidationError

from battery.data.adapters.parquet import LocalArtifactStore, LocalParquetRepository
from battery.tools.mcp_server import (
    call_mcp_tool,
    create_mcp_server,
    list_mcp_tools,
)
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import (
    DatasetCatalogResult,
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
            self.assertEqual([t["name"] for t in tools], ["list_datasets", "analyze_dcr"])
            for tool_def in tools:
                self.assertIn("inputSchema", tool_def)
                self.assertIn("outputSchema", tool_def)
                self.assertIn("meta", tool_def)
            dcr_meta = tools[1]["meta"]
            assert isinstance(dcr_meta, dict)
            self.assertEqual(dcr_meta["accepted_modalities"], ["cycling"])
            self.assertEqual(
                dcr_meta["required_columns"],
                ["test_time_second", "voltage_volt", "current_ampere"],
            )
            self.assertGreaterEqual(len(dcr_meta["scientific_requirements"]), 3)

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

    def test_create_mcp_server_registers_strict_tools_with_capability_metadata(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pulse"
            write_synthetic_dataset(root)
            repo = LocalParquetRepository(root)

            class _FakeArgModelBase(BaseModel):
                pass

            class _FakeFuncMetadata:
                def __init__(self, *, arg_model: type[BaseModel], output_model: object) -> None:
                    self.arg_model = arg_model
                    self.output_model = output_model

            class _FakeTool:
                def __init__(
                    self,
                    *,
                    fn: object,
                    name: str,
                    description: str,
                    parameters: dict[str, object],
                    fn_metadata: _FakeFuncMetadata,
                    is_async: bool,
                    meta: dict[str, object],
                ) -> None:
                    self.fn = fn
                    self.name = name
                    self.description = description
                    self.parameters = parameters
                    self.fn_metadata = fn_metadata
                    self.is_async = is_async
                    self.meta = meta

            class _FakeMCPServer:
                def __init__(
                    self,
                    name: str,
                    *,
                    instructions: str | None = None,
                    tools: list[_FakeTool],
                ) -> None:
                    self.name = name
                    self.instructions = instructions
                    self.tools = {tool.name: tool for tool in tools}

                def run(self) -> None:
                    return None

            fake_mcp = ModuleType("mcp")
            fake_server = ModuleType("mcp.server")
            fake_mcpserver = ModuleType("mcp.server.mcpserver")
            fake_mcpserver.MCPServer = _FakeMCPServer  # type: ignore[attr-defined]
            fake_tools = ModuleType("mcp.server.mcpserver.tools")
            fake_tools.Tool = _FakeTool  # type: ignore[attr-defined]
            fake_utilities = ModuleType("mcp.server.mcpserver.utilities")
            fake_func_metadata = ModuleType("mcp.server.mcpserver.utilities.func_metadata")
            fake_func_metadata.ArgModelBase = _FakeArgModelBase  # type: ignore[attr-defined]
            fake_func_metadata.FuncMetadata = _FakeFuncMetadata  # type: ignore[attr-defined]

            with patch.dict(
                sys.modules,
                {
                    "mcp": fake_mcp,
                    "mcp.server": fake_server,
                    "mcp.server.mcpserver": fake_mcpserver,
                    "mcp.server.mcpserver.tools": fake_tools,
                    "mcp.server.mcpserver.utilities": fake_utilities,
                    "mcp.server.mcpserver.utilities.func_metadata": fake_func_metadata,
                },
            ):
                server = create_mcp_server(repo=repo, name="test-battery")
                self.assertEqual(server.name, "test-battery")  # type: ignore[attr-defined]
                self.assertTrue(server.instructions)  # type: ignore[attr-defined]
                registered_tools: dict[str, _FakeTool] = server.tools  # type: ignore[attr-defined]
                self.assertEqual(set(registered_tools.keys()), {"list_datasets", "analyze_dcr"})

                dcr_tool = registered_tools["analyze_dcr"]
                self.assertFalse(dcr_tool.parameters.get("additionalProperties", True))
                self.assertEqual(dcr_tool.meta["accepted_modalities"], ["cycling"])
                self.assertIs(dcr_tool.fn_metadata.output_model, DCRResult)
                with self.assertRaises(ValidationError):
                    dcr_tool.fn_metadata.arg_model.model_validate({"measurement_times_s": [10.0]})

                assert callable(dcr_tool.fn)
                result = dcr_tool.fn(method={"measurement_times_s": [10.0]}, group_by=["cell"])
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
                    {
                        "mcp": None,
                        "mcp.server": None,
                        "mcp.server.mcpserver": None,
                        "mcp.server.mcpserver.tools": None,
                        "mcp.server.mcpserver.utilities": None,
                        "mcp.server.mcpserver.utilities.func_metadata": None,
                    },
                ),
                self.assertRaisesRegex(ImportError, r"\.\[mcp\]"),
            ):
                create_mcp_server(repo=repo)


if __name__ == "__main__":
    unittest.main()
