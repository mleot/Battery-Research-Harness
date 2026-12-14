"""Decode a saved tool request into the JSON arguments accepted by the MCP adapter."""

import json

from pydantic import JsonValue
from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.events import CollectionEndEvent, CollectionStartEvent, DocumentStartEvent

from battery.domain.base import DomainModel


class SavedRequest(DomainModel):
    tool: str
    arguments: dict[str, JsonValue]


def read_arguments(data: bytes, tool: str) -> dict[str, JsonValue]:
    """Read one UTF-8 YAML 1.2 document within the transport's file size bound."""
    try:
        source = data.decode("utf-8-sig")
        yaml = YAML(typ="safe", pure=True)
        depth = 0
        for count, event in enumerate(yaml.parse(source)):
            if count > 8192 or depth > 32:
                raise ValueError("Request YAML exceeds the structural limit.")
            if getattr(event, "anchor", None) or getattr(event, "tag", None):
                raise ValueError("Request YAML cannot contain aliases, anchors or explicit tags.")
            if isinstance(event, DocumentStartEvent) and event.version not in (None, (1, 2)):
                raise ValueError("Request files use YAML 1.2.")
            if isinstance(event, CollectionStartEvent):
                depth += 1
            elif isinstance(event, CollectionEndEvent):
                depth -= 1
        request = SavedRequest.model_validate(yaml.load(source), strict=True)
        # Reject non-finite floats before they reach JSON-RPC or a scientific contract.
        json.dumps(request.arguments, allow_nan=False)
    except (UnicodeError, YAMLError, ValueError, TypeError, OverflowError) as error:
        raise ValueError(
            "Expected one UTF-8 YAML request with tool and arguments, unique string keys "
            "and finite JSON values. Anchors, aliases and explicit tags are unsupported."
        ) from error
    if request.tool != tool:
        raise ValueError("The tool in the YAML file must match the selected MCP tool.")
    return request.arguments
