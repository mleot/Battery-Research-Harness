"""Inline, size-bounded BDF CSV intake with form-mode sign confirmation."""

import asyncio
import csv
from base64 import b64decode, urlsafe_b64encode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import polars as pl
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.extension import Extension
from mcp_types import CallToolRequestParams, ElicitResult
from pydantic import Field

from battery.data.adapters.upload import uploaded_catalog
from battery.domain.base import DomainModel
from battery.domain.dataset import DatasetOrigin
from battery.tools.handlers import analyze_dcr
from battery.tools.review import analysis_review
from battery.tools.schemas import DCRRequest, DCRResult

LIMIT = 128 * 1024
UPLOAD_TOOL = "analyze_uploaded_dcr"
MODERN = "2026-07-28"


def tool_error(message: str) -> dict:
    return {
        "resultType": "complete",
        "isError": True,
        "content": [{"type": "text", "text": message}],
    }


class Digest(DomainModel):
    algorithm: Literal["sha-256"] = Field(description="Hash algorithm.")
    value: str = Field(
        pattern=r"^[A-Za-z0-9_-]{43}$", description="Base64url SHA-256 without padding."
    )


class InlineFile(DomainModel):
    id: str = Field(
        min_length=1, max_length=128, description="Client file identifier within this call."
    )
    name: str | None = Field(default=None, description="Optional display filename.")
    mimeType: Literal["text/csv", "application/octet-stream"] = Field(
        description="Media type of the selected file."
    )
    size: int = Field(strict=True, ge=0, le=LIMIT, description="Decoded size in bytes.")
    digest: Digest | None = Field(
        default=None, description="Optional digest of the original file bytes."
    )
    data: str = Field(
        default="", description="RFC 4648 base64 file bytes.", max_length=4 * ((LIMIT + 2) // 3)
    )

    def decode(self) -> bytes:
        payload = b64decode(self.data, validate=True)
        if len(payload) != self.size:
            raise ValueError("File size mismatch or missing inline bytes")
        if self.digest:
            digest = urlsafe_b64encode(sha256(payload).digest()).decode().rstrip("=")
            if digest != self.digest.value:
                raise ValueError("File digest mismatch")
        return payload


class Upload(DomainModel):
    file: InlineFile = Field(description="A user-selected BDF cycling CSV.")
    origin: DatasetOrigin = Field(description="How the supplied cycling trace was produced.")


def upload_definition() -> dict:
    schema = Upload.model_json_schema()
    file_schema = schema["$defs"].pop("InlineFile")
    file_schema["x-mcp-file"] = {"accept": [".csv", "text/csv"], "maxSize": LIMIT}
    schema["properties"]["file"] = file_schema
    return {
        "name": UPLOAD_TOOL,
        "description": "Analyze a small inline BDF cycling CSV after confirming the current convention.",
        "inputSchema": schema,
        "outputSchema": DCRResult.model_json_schema(),
    }


def _analyze(payload: bytes, origin: DatasetOrigin, revision: str) -> dict:
    with TemporaryDirectory() as tmp:
        try:
            repo = uploaded_catalog(Path(tmp), payload, origin)
        except (ValueError, csv.Error, pl.exceptions.PolarsError):
            return tool_error(
                "Invalid BDF CSV. Check the canonical cycling headers, numeric values and time order."
            )
        result = analyze_dcr(DCRRequest(), repo=repo, code_revision=revision)
        return {
            "resultType": "complete",
            "structuredContent": result.model_dump(mode="json"),
            "content": [
                {"type": "text", "text": analysis_review(result)},
                {"type": "text", "text": result.model_dump_json()},
            ],
        }


class Files(Extension):
    identifier = "io.modelcontextprotocol/files"

    def __init__(self, revision: str) -> None:
        self.revision = revision

    def settings(self) -> dict:
        return {"maxInlineBytes": LIMIT}

    async def list_upload(self, ctx: ServerRequestContext, call_next: CallNext) -> HandlerResult:
        result = await call_next(ctx)
        if (
            ctx.method == "tools/list"
            and ctx.protocol_version == MODERN
            and isinstance(result, dict)
        ):
            caps = (ctx.meta or {}).get("io.modelcontextprotocol/clientCapabilities", {})
            settings = (caps.get("extensions") or {}).get(self.identifier)
            if isinstance(settings, dict) and "revision" not in settings:
                return {
                    **result,
                    "tools": [*result["tools"], upload_definition()],
                    "ttlMs": 0,
                    "cacheScope": "private",
                }
        return result

    async def intercept_tool_call(
        self, params: CallToolRequestParams, ctx: ServerRequestContext, call_next: CallNext
    ) -> HandlerResult:
        if params.name != UPLOAD_TOOL or ctx.protocol_version != MODERN:
            return await call_next(ctx)
        try:
            upload = Upload.model_validate(params.arguments)
            payload = upload.file.decode()
        except ValueError:
            return tool_error(
                "Expected an inline CSV with valid base64, matching size and optional SHA-256."
            )
        caps = ctx.session.client_capabilities
        if caps is None or caps.elicitation is None or caps.elicitation.form is None:
            return tool_error("This tool requires a client that supports form elicitation.")
        if not params.input_responses:
            return {
                "resultType": "input_required",
                "requestState": "confirm-sign",
                "inputRequests": {
                    "sign": {
                        "method": "elicitation/create",
                        "params": {
                            "mode": "form",
                            "message": "Does positive current mean charging in this CSV?",
                            "requestedSchema": {
                                "type": "object",
                                "properties": {
                                    "chargingPositive": {
                                        "type": "boolean",
                                        "title": "Positive current means charging",
                                    }
                                },
                                "required": ["chargingPositive"],
                            },
                        },
                    }
                },
            }
        answer = params.input_responses.get("sign")
        if params.request_state != "confirm-sign" or not isinstance(answer, ElicitResult):
            return tool_error("Missing verified current-convention response.")
        if answer.action != "accept":
            return tool_error(f"Current-convention confirmation ended with {answer.action}.")
        if (answer.content or {}).get("chargingPositive") is not True:
            return tool_error("This analysis requires charging-positive current.")
        return await asyncio.to_thread(_analyze, payload, upload.origin, self.revision)
