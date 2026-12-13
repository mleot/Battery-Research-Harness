"""MCP transport adapter exposing registered scientific tools over Model Context Protocol."""

import argparse
import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol as Interface

from pydantic import JsonValue
from pydantic_core import PydanticUndefined

from battery.data.adapters.bda import BdaFaradaySource
from battery.data.adapters.parquet import LocalArtifactStore, LocalParquetRepository
from battery.data.repository import ArtifactStore, BatteryRepository, RemoteDatasetSource
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import ToolResult


def list_mcp_tools(registry: ToolRegistry) -> tuple[dict[str, JsonValue], ...]:
    """Export MCP-compatible tool definitions with JSON schemas from the registry."""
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


def _make_fastmcp_handler(tool: RegisteredTool) -> Callable[..., ToolResult]:
    """Build a flat-signature callable aligned with tool.request_type and tool.result_type."""
    parameters: list[inspect.Parameter] = []
    annotations: dict[str, object] = {}

    for field_name, field_info in tool.request_type.model_fields.items():
        if field_info.default is not PydanticUndefined:
            default: object = field_info.default
        elif field_info.default_factory is not None:
            default = field_info.default_factory()  # type: ignore[call-arg]
        else:
            default = inspect.Parameter.empty

        parameters.append(
            inspect.Parameter(
                name=field_name,
                kind=inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=field_info.annotation,
            )
        )
        annotations[field_name] = field_info.annotation

    annotations["return"] = tool.result_type

    def _invoke(**kwargs: object) -> ToolResult:
        request = tool.request_type.model_validate(kwargs)
        return tool.handler(request)

    _invoke.__name__ = tool.capability.name
    _invoke.__doc__ = tool.capability.description
    _invoke.__annotations__ = annotations
    _invoke.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=parameters,
        return_annotation=tool.result_type,
    )
    return _invoke


class _RunnableServer(Interface):
    def run(self) -> None: ...


def create_mcp_server(
    *,
    registry: ToolRegistry | None = None,
    repo: BatteryRepository | None = None,
    artifact_store: ArtifactStore | None = None,
    code_revision: str = "0.1.0",
    remote: RemoteDatasetSource | None = None,
    name: str = "battery-research",
) -> _RunnableServer:
    """Create an MCP server exposing every tool in the given or default registry."""
    if registry is None:
        if repo is None:
            raise ValueError("either registry or repo must be provided")
        registry = build_default_registry(
            repo=repo,
            artifact_store=artifact_store,
            code_revision=code_revision,
            remote=remote,
        )

    try:
        from mcp.server.mcpserver import MCPServer
    except ModuleNotFoundError:
        try:
            from mcp.server.fastmcp import FastMCP as MCPServer
        except ImportError as error:
            raise ImportError(
                "The optional 'mcp' package is required to run the MCP server. "
                "Install it with: python -m pip install -e '.[mcp]'"
            ) from error

    server = MCPServer(name)
    for capability in registry.list_capabilities():
        tool = registry.get(capability.name, capability.version)
        server.add_tool(
            _make_fastmcp_handler(tool),
            name=capability.name,
            description=capability.description,
        )
    return server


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
    parser.add_argument(
        "--bda-cache", type=Path, help="Enable the pinned Faraday BDA dataset in this cache"
    )
    args = parser.parse_args()
    repo = LocalParquetRepository(args.catalog)
    store = LocalArtifactStore(args.artifacts) if args.artifacts is not None else None
    remote = BdaFaradaySource(args.bda_cache) if args.bda_cache is not None else None
    server = create_mcp_server(repo=repo, artifact_store=store, remote=remote)
    server.run()


if __name__ == "__main__":
    main()
