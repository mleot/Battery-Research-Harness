"""Expose registered battery tools over the Model Context Protocol.

The MCP SDK is an optional dependency (``pip install -e ".[mcp]"``) and is imported only here.
The server calls the same registered handlers as direct Python and workflow callers.
"""

import argparse
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from battery.data.adapters.local_artifacts import LocalArtifactStore
from battery.data.adapters.parquet import LocalParquetRepository
from battery.tools.capabilities import DCR_CAPABILITY, ToolCapability
from battery.tools.registry import ToolRegistry
from battery.tools.runtime import build_registry
from battery.tools.schemas import DCRRequest, DCRResult


def create_server(registry: ToolRegistry) -> FastMCP:
    """Build an MCP server whose tools delegate to ``registry``."""
    server = FastMCP("battery-research")
    dcr = registry.get(DCR_CAPABILITY.name, DCR_CAPABILITY.version)

    def analyze_dcr(request: DCRRequest) -> DCRResult:
        result = dcr.call(request)
        if not isinstance(result, DCRResult):
            raise TypeError(f"analyze_dcr returned {type(result).__name__}")
        return result

    def list_capabilities() -> list[ToolCapability]:
        return list(registry.capabilities())

    server.add_tool(
        analyze_dcr,
        name=DCR_CAPABILITY.name,
        description=DCR_CAPABILITY.description,
        structured_output=True,
    )
    server.add_tool(
        list_capabilities,
        name="list_capabilities",
        description="List each tool's accepted data, required columns, and scientific checks.",
        structured_output=True,
    )
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve battery tools over MCP stdio.")
    parser.add_argument("catalog", type=Path, help="Directory containing catalog.json")
    parser.add_argument("--artifacts", type=Path, help="Directory for per-pulse result tables")
    args = parser.parse_args()
    registry = build_registry(
        repo=LocalParquetRepository(args.catalog),
        artifact_store=LocalArtifactStore(args.artifacts) if args.artifacts else None,
    )
    create_server(registry).run()


if __name__ == "__main__":
    main()
