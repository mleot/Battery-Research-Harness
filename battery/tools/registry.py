"""Runtime registry mapping tool names and versions to typed handlers."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from battery.tools.capabilities import ToolCapability
from battery.tools.schemas import ToolRequest, ToolResult


@dataclass(frozen=True)
class RegisteredTool:
    """One registered tool version with its capability metadata, schemas, and callable."""

    capability: ToolCapability
    request_type: type[ToolRequest]
    result_type: type[ToolResult]
    handler: Callable[[Any], Any]


class ToolRegistry:
    """In-memory registry for typed scientific analysis tools."""

    def __init__(self) -> None:
        self._tools: dict[tuple[str, str], RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        key = (tool.capability.name, tool.capability.version)
        if key in self._tools:
            raise ValueError(f"tool already registered: {key[0]}@{key[1]}")
        self._tools[key] = tool

    def get(self, name: str, version: str) -> RegisteredTool:
        key = (name, version)
        if key not in self._tools:
            raise KeyError(f"unknown tool: {name}@{version}")
        return self._tools[key]

    def list_capabilities(self) -> tuple[ToolCapability, ...]:
        return tuple(tool.capability for tool in self._tools.values())
