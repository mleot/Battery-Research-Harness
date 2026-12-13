"""Runtime registry that binds tool capabilities to typed request and result contracts."""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import JsonValue

from battery.domain.base import DomainModel
from battery.tools.capabilities import ToolCapability


@dataclass(frozen=True)
class RegisteredTool:
    """A capability with its concrete contracts and an invocation with dependencies bound."""

    capability: ToolCapability
    request_type: type[DomainModel]
    result_type: type[DomainModel]
    invoke: Callable[[DomainModel], DomainModel]

    def call(self, request: DomainModel) -> DomainModel:
        """Invoke with a request of the registered type and check the result type."""
        if not isinstance(request, self.request_type):
            raise TypeError(
                f"{self.capability.name} expects {self.request_type.__name__}, "
                f"got {type(request).__name__}"
            )
        result = self.invoke(request)
        if not isinstance(result, self.result_type):
            raise TypeError(
                f"{self.capability.name} returned {type(result).__name__}, "
                f"expected {self.result_type.__name__}"
            )
        return result

    def call_json(self, arguments: dict[str, JsonValue]) -> DomainModel:
        """Validate JSON arguments against the request schema, then invoke."""
        return self.call(self.request_type.model_validate(arguments))


class ToolRegistry:
    """Register tools at an entry point and resolve them by exact name and version."""

    def __init__(self) -> None:
        self._tools: dict[tuple[str, str], RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        key = (tool.capability.name, tool.capability.version)
        if key in self._tools:
            raise ValueError(f"tool already registered: {key[0]} {key[1]}")
        self._tools[key] = tool

    def get(self, name: str, version: str) -> RegisteredTool:
        try:
            return self._tools[(name, version)]
        except KeyError:
            raise KeyError(f"no registered tool {name} {version}") from None

    def capabilities(self) -> tuple[ToolCapability, ...]:
        return tuple(tool.capability for tool in self._tools.values())
