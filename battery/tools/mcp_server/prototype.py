"""Opt-in MCP 2026-07-28 extensions for a single-user stdio server."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.extension import Extension, MethodBinding, ResourceBinding
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.resources.types import TextResource
from mcp.server.mcpserver.server import require_client_extension
from mcp.server.mcpserver.tools import Tool
from mcp.shared.exceptions import MCPError
from mcp_types import CallToolRequestParams, InputResponses, PaginatedRequestParams, RequestParams
from pydantic import Field, ValidationError

from battery.tools.mcp_server import call_mcp_tool
from battery.tools.mcp_server.files import MODERN, Files, tool_error
from battery.tools.mcp_server.jobs import Jobs
from battery.tools.registry import ToolRegistry

VERSIONS = frozenset({MODERN})
SKILL_URI = "skill://battery-dcr/SKILL.md"


class SkillParams(RequestParams):
    uri: str


class Skills(Extension):
    identifier = "io.modelcontextprotocol/skills"

    def __init__(self) -> None:
        root = files(__package__).joinpath("skills/battery-dcr")
        self.bindings = []
        manifest = []
        for filename, mime in (("SKILL.md", "text/markdown"), ("request.yaml", "application/yaml")):
            data = root.joinpath(filename).read_bytes()
            uri = f"skill://battery-dcr/{filename}"
            resource = TextResource(
                uri=uri, name=filename, mime_type=mime, text=data.decode("utf-8")
            )
            self.bindings.append(ResourceBinding(resource))
            manifest.append(
                {"uri": uri, "size": len(data), "digest": "sha256:" + sha256(data).hexdigest()}
            )
        header = self.bindings[0].resource.text.split("---", 2)[1].strip().splitlines()
        self.entry = {
            "uri": SKILL_URI,
            "frontmatter": dict(line.split(": ", 1) for line in header),
            "resources": manifest,
        }

    def resources(self) -> list[ResourceBinding]:
        return self.bindings

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("skills/list", PaginatedRequestParams, self.list, VERSIONS),
            MethodBinding("skills/get", SkillParams, self.get, VERSIONS),
        ]

    async def list(self, ctx: ServerRequestContext, params: PaginatedRequestParams) -> dict:
        if params.cursor:
            raise MCPError(code=-32602, message="Unknown skills cursor")
        return {
            "resultType": "complete",
            "ttlMs": 300000,
            "cacheScope": "public",
            "skills": [self.entry],
        }

    async def get(self, ctx: ServerRequestContext, params: SkillParams) -> dict:
        if params.uri != SKILL_URI:
            raise MCPError(code=-32602, message="Unknown skill URI")
        return {
            "resultType": "complete",
            "ttlMs": 300000,
            "cacheScope": "public",
            "skill": self.entry,
        }


class TaskParams(RequestParams):
    task_id: str = Field(alias="taskId")


class UpdateParams(TaskParams):
    input_responses: InputResponses = Field(alias="inputResponses")


class Tasks(Extension):
    identifier = "io.modelcontextprotocol/tasks"

    def __init__(self, registry: ToolRegistry, jobs: Jobs) -> None:
        self.registry = registry
        self.jobs = jobs

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("tasks/get", TaskParams, self.handle, VERSIONS),
            MethodBinding("tasks/update", UpdateParams, self.handle, VERSIONS),
            MethodBinding("tasks/cancel", TaskParams, self.handle, VERSIONS),
        ]

    async def handle(self, ctx: ServerRequestContext, params: TaskParams) -> dict:
        require_client_extension(ctx, self.identifier)
        try:
            if ctx.method == "tasks/cancel":
                self.jobs.cancel(params.task_id)
            else:
                task = self.jobs.get(params.task_id)
                if ctx.method == "tasks/get":
                    return task
                # Catalog DCR tasks have no pending inputs. Ignore already-satisfied or unknown keys.
        except KeyError as error:
            raise MCPError(code=-32602, message="Unknown task ID") from error
        return {"resultType": "complete"}

    async def intercept_tool_call(
        self, params: CallToolRequestParams, ctx: ServerRequestContext, call_next: CallNext
    ) -> HandlerResult:
        caps = ctx.session.client_capabilities
        if (
            ctx.protocol_version != MODERN
            or params.name != "analyze_dcr"
            or caps is None
            or self.identifier not in (caps.extensions or {})
        ):
            return await call_next(ctx)

        def run() -> dict:
            try:
                result = call_mcp_tool(self.registry, params.name, params.arguments or {})
            except ValidationError:
                return tool_error("Invalid DCR arguments. Check the published input schema.")
            return {
                "resultType": "complete",
                "structuredContent": result,
                "content": [{"type": "text", "text": json.dumps(result)}],
            }

        try:
            return self.jobs.start(run)
        except ValueError as error:
            return tool_error(str(error))


def create_prototype(
    name: str,
    instructions: str,
    tools: list[Tool],
    registry: ToolRegistry,
    root: Path,
    revision: str,
) -> MCPServer:
    jobs = Jobs(root)
    uploads = Files(revision, frozenset(tool.name for tool in tools))

    @asynccontextmanager
    async def lifespan(server: MCPServer) -> AsyncIterator[dict]:
        try:
            yield {}
        finally:
            jobs.close()

    return MCPServer(
        name,
        instructions=instructions,
        version=revision,
        tools=tools,
        extensions=[Skills(), Tasks(registry, jobs), uploads],
        middleware=[uploads.file_requests],
        lifespan=lifespan,
    )
