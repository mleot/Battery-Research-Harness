"""Tests for MCP tool schema export, JSON dispatch, discovery tool, and MCPServer wiring."""

import asyncio
import importlib.util
import json
import sys
import unittest
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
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
    CapacityResult,
    DatasetCatalogResult,
    DCRResult,
    PrepareDatasetResult,
)
from examples.synthetic_cycling import write_synthetic_dataset
from examples.synthetic_database import write_synthetic_database

_MCP_AVAILABLE = importlib.util.find_spec("mcp") is not None


def _extract_tool_payload(result: object) -> Mapping[str, object]:
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, Mapping):
        return structured
    content = getattr(result, "content", ())
    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parsed = json.loads(text)
            if isinstance(parsed, Mapping):
                return parsed
    raise AssertionError(f"Unable to extract JSON payload from MCP tool result: {result!r}")


def _assert_all_schema_fields_documented(
    test_case: unittest.TestCase, schema: Mapping[str, object], *, tool_name: str
) -> None:
    properties = schema.get("properties", {})
    assert isinstance(properties, Mapping)
    for field_name, field_schema in properties.items():
        assert isinstance(field_schema, Mapping)
        test_case.assertTrue(
            field_schema.get("description"),
            f"{tool_name}.{field_name} is missing a schema description",
        )
    defs = schema.get("$defs", {})
    assert isinstance(defs, Mapping)
    for def_name, def_schema in defs.items():
        assert isinstance(def_schema, Mapping)
        def_props = def_schema.get("properties", {})
        assert isinstance(def_props, Mapping)
        for field_name, field_schema in def_props.items():
            assert isinstance(field_schema, Mapping)
            test_case.assertTrue(
                field_schema.get("description"),
                f"{tool_name}.$defs.{def_name}.{field_name} is missing a schema description",
            )


@asynccontextmanager
async def _open_live_mcp_session(
    catalog_dir: Path,
    *,
    bda_cache_dir: Path | None = None,
) -> AsyncIterator[tuple[object, object]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-m", "battery.tools.mcp_server", str(catalog_dir)]
    if bda_cache_dir is not None:
        args.extend(["--bda-cache", str(bda_cache_dir)])

    server_params = StdioServerParameters(
        command=sys.executable,
        args=args,
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_result = await session.initialize()
        yield session, init_result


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
                [
                    "list_datasets",
                    "analyze_dcr",
                    "analyze_cycle_capacity",
                    "prepare_dataset",
                    "research",
                ],
            )
            for tool_def in tools:
                self.assertIn("inputSchema", tool_def)
                self.assertIn("outputSchema", tool_def)
                self.assertIn("meta", tool_def)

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
                self.assertEqual(
                    set(registered_tools.keys()),
                    {
                        "list_datasets",
                        "analyze_dcr",
                        "analyze_cycle_capacity",
                        "prepare_dataset",
                        "research",
                    },
                )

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


@unittest.skipUnless(_MCP_AVAILABLE, "optional 'mcp' extra is not installed")
class LiveMCPSmokeTests(unittest.TestCase):
    """Live stdio smoke tests exercising strict MCP 2.x discovery, preparation, and capacity."""

    def test_live_mcp_stdio_discovery_prepare_and_capacity_smoke(self) -> None:
        async def _run() -> None:
            with TemporaryDirectory() as tmp:
                catalog_dir = Path(tmp) / "db"
                bda_cache_dir = Path(tmp) / "bda-cache"
                write_synthetic_database(catalog_dir, cells_per_design=1, aging_cycles=2)

                async with _open_live_mcp_session(catalog_dir, bda_cache_dir=bda_cache_dir) as (
                    session,
                    init_result,
                ):
                    self.assertTrue(getattr(init_result, "instructions", None))

                    tools_response = await session.list_tools()  # type: ignore[attr-defined]
                    tools = {tool.name: tool for tool in tools_response.tools}
                    self.assertEqual(
                        set(tools.keys()),
                        {
                            "list_datasets",
                            "analyze_dcr",
                            "analyze_cycle_capacity",
                            "prepare_dataset",
                            "research",
                        },
                    )
                    for tool_name, tool in tools.items():
                        schema = getattr(tool, "inputSchema", None) or getattr(
                            tool, "input_schema", None
                        )
                        assert isinstance(schema, Mapping)
                        self.assertFalse(
                            schema.get("additionalProperties", True),
                            f"{tool_name} must forbid unknown top-level arguments",
                        )
                        if tool_name in {
                            "list_datasets",
                            "prepare_dataset",
                            "research",
                            "analyze_cycle_capacity",
                        }:
                            _assert_all_schema_fields_documented(self, schema, tool_name=tool_name)
                        meta = getattr(tool, "meta", None)
                        self.assertIsInstance(meta, Mapping, f"{tool_name} missing capability meta")

                    from battery.tools.research import research

                    for key in ("brendel", "mixed-current", "missing"):
                        lookup = await session.call_tool("research", {"id": key})
                        self.assertEqual(
                            lookup.structured_content, research(key).model_dump(mode="json")
                        )
                        self.assertIn(
                            "Unknown" if key == "missing" else "1.61%", lookup.content[0].text
                        )
                    catalog_call = await session.call_tool("list_datasets", {})  # type: ignore[attr-defined]
                    self.assertFalse(catalog_call.is_error)
                    catalog = DatasetCatalogResult.model_validate(
                        _extract_tool_payload(catalog_call)
                    )
                    remote_entries = [
                        entry for entry in catalog.datasets if getattr(entry, "status", None)
                    ]
                    self.assertEqual(len(remote_entries), 1)
                    self.assertEqual(remote_entries[0].dataset.dataset_id, "bda-faraday-rate")
                    self.assertEqual(remote_entries[0].status, "remote")
                    self.assertFalse(bda_cache_dir.exists())

                    rate_entries = [
                        entry
                        for entry in catalog.datasets
                        if getattr(entry, "protocol_family", None) == "rate_capability"
                    ]
                    self.assertGreaterEqual(len(rate_entries), 1)
                    target = rate_entries[0].dataset

                    prep_call = await session.call_tool(  # type: ignore[attr-defined]
                        "prepare_dataset",
                        {"dataset_id": target.dataset_id, "revision": target.revision},
                    )
                    self.assertFalse(prep_call.is_error)
                    prep = PrepareDatasetResult.model_validate(_extract_tool_payload(prep_call))
                    self.assertEqual(prep.status, "ready")
                    self.assertEqual(prep.dataset, target)

                    missing_call = await session.call_tool(  # type: ignore[attr-defined]
                        "prepare_dataset",
                        {"dataset_id": "bda-faraday-rate", "revision": 1},
                    )
                    self.assertFalse(missing_call.is_error)
                    missing = PrepareDatasetResult.model_validate(
                        _extract_tool_payload(missing_call)
                    )
                    self.assertEqual(missing.status, "not_found")
                    self.assertFalse(bda_cache_dir.exists())

                    cap_call = await session.call_tool(  # type: ignore[attr-defined]
                        "analyze_cycle_capacity",
                        {
                            "lens": "rate_capability",
                            "dataset": {
                                "dataset_id": target.dataset_id,
                                "revision": target.revision,
                            },
                        },
                    )
                    self.assertFalse(cap_call.is_error)
                    self.assertIn("Discharge (Ah)", cap_call.content[0].text)
                    self.assertEqual(
                        json.loads(cap_call.content[1].text), cap_call.structured_content
                    )
                    capacity = CapacityResult.model_validate(_extract_tool_payload(cap_call))
                    self.assertEqual(capacity.status, "success")
                    self.assertGreater(len(capacity.cycles), 0)

                    bad_call = await session.call_tool(  # type: ignore[attr-defined]
                        "list_datasets",
                        {"unknown_field": 123},
                    )
                    self.assertTrue(bad_call.is_error)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
