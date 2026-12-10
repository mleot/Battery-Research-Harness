"""Shared validation for immutable domain metadata."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonBlankText = Annotated[str, StringConstraints(pattern=r"\S")]
Revision = Annotated[int, Field(ge=1, strict=True)]


class DomainModel(BaseModel):
    """Base for fixed metadata and configuration records."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
