"""Offline discovery of papers, methods and their archived evidence."""

from functools import cache
from importlib.resources import files
from typing import Annotated, Literal

from pydantic import Field

from battery.domain.base import DomainModel, NonBlankText
from battery.tools.schemas import ToolRequest, ToolResult

Identifier = Annotated[str, Field(pattern=r"^([a-z][a-z0-9-]*|P00[134])$")]


class Paper(DomainModel):
    id: Identifier
    title: NonBlankText
    authors: tuple[NonBlankText, ...] = Field(min_length=1)
    year: int = Field(ge=1800, le=2100, strict=True)
    url: str = Field(
        pattern=r"^https://(doi\.org/10\.\d{4,9}/[A-Za-z0-9._/-]+|arxiv\.org/abs/\d{4}\.\d{4,5}(v[1-9]\d*)?)$"
    )


class Resource(DomainModel):
    id: Identifier
    kind: Literal["dataset", "simulation", "software"]
    title: NonBlankText
    url: str = Field(pattern=r"^(https://[\w.-]+/|docs/)\S+$")


class Method(DomainModel):
    id: Identifier
    relationship: Literal["adaptation", "extension", "parameterization", "original", "inspiration"]
    papers: tuple[Identifier, ...]
    resources: tuple[Identifier, ...]
    implementation: NonBlankText
    evidence: tuple[NonBlankText, ...]
    difference: NonBlankText


class ResearchRequest(ToolRequest):
    id: NonBlankText | None = Field(
        default=None, description="Exact paper, method or resource ID. Omit to list all."
    )


class ResearchResult(ToolResult):
    version: Literal[1]
    status: Literal["success", "unknown_id"] = "success"
    papers: tuple[Paper, ...]
    resources: tuple[Resource, ...]
    methods: tuple[Method, ...]


@cache
def catalog() -> ResearchResult:
    return ResearchResult.model_validate_json(
        files("battery.tools").joinpath("research.json").read_bytes()
    )


def research(id: str | None = None) -> ResearchResult:
    """Resolve an ID and include directly linked methods with their sources."""
    query = ResearchRequest(id=id)
    data = catalog()
    if query.id is None:
        return data
    methods = tuple(m for m in data.methods if id == m.id or id in m.papers + m.resources)
    sources = {s for m in methods for s in m.papers + m.resources}
    return ResearchResult(
        version=data.version,
        status="success" if methods else "unknown_id",
        methods=methods,
        papers=tuple(p for p in data.papers if p.id in sources),
        resources=tuple(r for r in data.resources if r.id in sources),
    )
