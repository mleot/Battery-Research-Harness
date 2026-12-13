"""Verify that the MCP transport exposes the registered DCR handler with typed schemas."""

import asyncio
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp.shared.memory import create_connected_server_and_client_session

from battery.data.adapters.parquet import LocalParquetRepository
from battery.domain.provenance import ExecutionContext
from battery.tools.mcp_server import create_server
from battery.tools.runtime import build_registry
from battery.tools.schemas import DCRResult
from examples.synthetic_database import write_synthetic_database

_CONTEXT = ExecutionContext(
    analysis_id="mcp-test",
    code_revision="test",
    environment_sha256="2" * 64,
    executed_at=datetime(2026, 1, 1, tzinfo=UTC),
)


class MCPServerTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory())) / "suite"
        write_synthetic_database(root, cells_per_design=1, aging_cycles=1)
        registry = build_registry(
            repo=LocalParquetRepository(root), context_factory=lambda: _CONTEXT
        )
        self.server = create_server(registry)

    def test_tools_are_listed_and_return_structured_dcr_results(self) -> None:
        async def exercise() -> tuple[list[str], dict, dict, bool]:
            async with create_connected_server_and_client_session(self.server) as client:
                tools = await client.list_tools()
                dcr_tool = next(tool for tool in tools.tools if tool.name == "analyze_dcr")
                call = await client.call_tool(
                    "analyze_dcr",
                    {"request": {"selection": {"protocol_family": "hppc"}, "group_by": ["cell"]}},
                )
                invalid = await client.call_tool("analyze_dcr", {"request": {"group_by": ["soc"]}})
                return (
                    sorted(tool.name for tool in tools.tools),
                    dcr_tool.inputSchema,
                    call.structuredContent,
                    invalid.isError,
                )

        names, input_schema, structured, invalid_is_error = asyncio.run(exercise())
        self.assertEqual(names, ["analyze_dcr", "list_capabilities"])
        self.assertIn("request", input_schema["properties"])
        result = DCRResult.model_validate(structured)
        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.summaries), 3 * 3)
        self.assertEqual(result.provenance.analysis_id, "mcp-test")
        self.assertTrue(invalid_is_error)


if __name__ == "__main__":
    unittest.main()
