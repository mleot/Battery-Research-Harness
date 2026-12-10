"""References to immutable measurement and simulation datasets."""

from typing import Literal, Self

from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText, Revision


class DatasetRef(DomainModel):
    """Metadata for an external artifact at one immutable dataset revision."""

    dataset_id: NonBlankText
    revision: Revision
    modality: Literal["cycling", "impedance", "microscopy", "mechanical", "simulation"]
    origin: Literal["experimental", "simulated"]
    cell_id: NonBlankText | None = None
    test_run_id: NonBlankText | None = None
    protocol_id: NonBlankText | None = None
    protocol_revision: Revision | None = None
    storage_uri: NonBlankText
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_version: NonBlankText
    row_count: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def _validate_provenance_links(self) -> Self:
        if self.origin == "simulated" and self.test_run_id is not None:
            raise ValueError("test_run_id identifies the physical test that produced a dataset")
        if (self.protocol_id is None) != (self.protocol_revision is None):
            raise ValueError("protocol_id and protocol_revision must be specified together")
        return self
