"""MCP transport adapter exposing registered scientific tools over Model Context Protocol."""

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol as Interface

from pydantic import JsonValue

from battery.data.adapters.battery_archive import ArchiveExport, BatteryArchiveSource
from battery.data.adapters.bda import BdaFaradaySource
from battery.data.adapters.parquet import LocalArtifactStore, LocalParquetRepository
from battery.data.repository import ArtifactStore, BatteryRepository, RemoteDatasetSource
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.research import ResearchResult
from battery.tools.review import analysis_review
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import CapacityResult, DCRResult, ToolResult


def list_mcp_tools(registry: ToolRegistry) -> tuple[dict[str, JsonValue], ...]:
    """Export MCP-compatible tool definitions with JSON schemas and capability metadata."""
    definitions: list[dict[str, JsonValue]] = []
    for capability in registry.list_capabilities():
        tool = registry.get(capability.name, capability.version)
        definitions.append(
            {
                "name": capability.name,
                "version": capability.version,
                "description": capability.description,
                "inputSchema": tool.request_type.model_json_schema(),
                "outputSchema": tool.result_type.model_json_schema(),
                "meta": capability.model_dump(mode="json"),
            }
        )
    return tuple(definitions)


def call_mcp_tool(
    registry: ToolRegistry,
    name: str,
    arguments: Mapping[str, JsonValue],
    *,
    version: str | None = None,
) -> dict[str, JsonValue]:
    """Validate JSON arguments against a registered tool contract and return JSON output."""
    tool = _resolve_tool(registry, name=name, version=version)
    request = tool.request_type.model_validate(arguments)
    result = tool.handler(request)
    return result.model_dump(mode="json")


def _resolve_tool(
    registry: ToolRegistry, *, name: str, version: str | None = None
) -> RegisteredTool:
    if version is not None:
        return registry.get(name, version)
    matches = [cap for cap in registry.list_capabilities() if cap.name == name]
    if not matches:
        raise KeyError(f"unknown tool: {name}")
    if len(matches) > 1:
        raise ValueError(f"multiple versions registered for {name}; specify version explicitly")
    return registry.get(matches[0].name, matches[0].version)


def _make_mcp_tool_handler(tool: RegisteredTool) -> Callable[..., ToolResult]:
    """Build a keyword-argument callable validated against tool.request_type."""

    def _invoke(**kwargs: object) -> ToolResult:
        request = tool.request_type.model_validate(kwargs)
        return tool.handler(request)

    _invoke.__name__ = tool.capability.name
    _invoke.__doc__ = tool.capability.description
    return _invoke


class _RunnableServer(Interface):
    def run(self) -> None: ...


_SERVER_INSTRUCTIONS = (
    "Scientific battery analysis server. Workflow: "
    "(1) Call list_datasets (with {} or catalog metadata filters) to discover local and "
    "configured remote datasets (dataset_id, revision, cell_id, design_id, test_run_id, "
    "modality, origin, and protocol_family). "
    "(2) Optionally call prepare_dataset with an exact dataset_id and revision to verify a "
    "local dataset or materialize a configured remote dataset before analysis. "
    "(3) Invoke analyze_dcr or analyze_cycle_capacity with discovered IDs and explicit method "
    "settings; analyze_cycle_capacity can also prepare a matching remote dataset when given an "
    "exact dataset key. "
    "Show the short review first, including exclusions and diagnostics. Use structuredContent "
    "for exact values, full rows and provenance. "
    "Conventions: stored cycling current is charging-positive (A), time in seconds (s), "
    "voltage in volts (V), temperature in Celsius (C), and resistance in ohms."
)


def create_mcp_server(
    *,
    registry: ToolRegistry | None = None,
    repo: BatteryRepository | None = None,
    artifact_store: ArtifactStore | None = None,
    code_revision: str = "0.1.0",
    remote: RemoteDatasetSource | None = None,
    name: str = "battery-research",
    prototype_state: Path | None = None,
    modeling: bool = False,
) -> _RunnableServer:
    """Create an MCPServer exposing every tool with strict request validation and metadata."""
    if registry is None:
        if repo is None:
            raise ValueError("either registry or repo must be provided")
        registry = build_default_registry(
            repo=repo,
            artifact_store=artifact_store,
            code_revision=code_revision,
            remote=remote,
            modeling=modeling,
        )

    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.tools import Tool
        from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
    except ImportError as error:
        raise ImportError(
            "The optional 'mcp' package (>=2.3) is required to run the MCP server. "
            "Install it with: python -m pip install -e '.[mcp]'"
        ) from error

    class ReviewMetadata(FuncMetadata):
        def convert_result(self, result: ToolResult) -> object:
            response = super().convert_result(result)
            if isinstance(result, DCRResult | CapacityResult):
                from mcp.types import TextContent

                response.content.insert(0, TextContent(type="text", text=analysis_review(result)))
            if isinstance(result, ResearchResult):
                from mcp.types import TextContent

                summary = "\n\n".join(f"**{m.id}** · {m.difference}" for m in result.methods)
                response.content.insert(
                    0,
                    TextContent(
                        type="text",
                        text=summary or "Unknown research ID. Call research with {} to list IDs.",
                    ),
                )
            return response

    mcp_tools = []
    for capability in registry.list_capabilities():
        tool = registry.get(capability.name, capability.version)
        strict_arg_model = type(
            f"{capability.name}Arguments",
            (tool.request_type, ArgModelBase),
            {
                "__doc__": tool.request_type.__doc__,
                "model_config": tool.request_type.model_config,
            },
        )
        fn_metadata = ReviewMetadata(
            arg_model=strict_arg_model,
            output_model=tool.result_type,
        )
        mcp_tools.append(
            Tool(
                fn=_make_mcp_tool_handler(tool),
                name=capability.name,
                description=capability.description,
                parameters=strict_arg_model.model_json_schema(by_alias=True),
                fn_metadata=fn_metadata,
                is_async=False,
                meta=capability.model_dump(mode="json"),
            )
        )

    if prototype_state is not None:
        from battery.tools.mcp_server.prototype import create_prototype

        return create_prototype(
            name, _SERVER_INSTRUCTIONS, mcp_tools, registry, prototype_state, code_revision
        )
    return MCPServer(name, instructions=_SERVER_INSTRUCTIONS, tools=mcp_tools)


def main() -> None:
    """Run the local MCP server against a Parquet catalog directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Directory containing catalog.json and Parquet")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help="Optional directory for persisting detailed analysis artifacts",
    )
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument(
        "--battery-archive-cache",
        type=Path,
        help="Enable the Sandia sample or a pinned local export",
    )
    parser.add_argument("--battery-archive-export", type=Path, help="Local export JSON manifest")
    sources.add_argument(
        "--bda-cache", type=Path, help="Enable the pinned Faraday BDA dataset in this cache"
    )
    parser.add_argument(
        "--prototype-state",
        type=Path,
        help="Enable prototype extensions using a private local task directory",
    )
    parser.add_argument(
        "--modeling",
        action="store_true",
        help="Enable optional PyBaMM and impedance tools (simulation extra)",
    )
    args = parser.parse_args()
    repo = LocalParquetRepository(args.catalog)
    store = LocalArtifactStore(args.artifacts) if args.artifacts is not None else None
    remote = BdaFaradaySource(args.bda_cache) if args.bda_cache is not None else None
    if args.battery_archive_export and not args.battery_archive_cache:
        parser.error("--battery-archive-export requires --battery-archive-cache")
    if args.battery_archive_cache:
        export = (
            ArchiveExport.model_validate_json(args.battery_archive_export.read_bytes())
            if args.battery_archive_export
            else None
        )
        remote = BatteryArchiveSource(args.battery_archive_cache, export=export)
    server = create_mcp_server(
        repo=repo,
        artifact_store=store,
        remote=remote,
        prototype_state=args.prototype_state,
        modeling=args.modeling,
    )
    server.run()
