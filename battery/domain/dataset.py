"""References to immutable measurement and simulation datasets."""

from typing import Literal, Self

from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText, Revision
from battery.domain.protocol import ProtocolFamily

DatasetModality = Literal["cycling", "impedance", "microscopy", "mechanical", "simulation"]
DatasetOrigin = Literal["experimental", "simulated"]


class DatasetKey(DomainModel):
    """An exact catalog identity supplied independently of artifact metadata."""

    dataset_id: NonBlankText = Field(
        description="Immutable identifier of the cataloged or configured dataset."
    )
    revision: Revision = Field(
        description="Positive integer revision identifying an exact dataset snapshot."
    )


class DatasetUpstream(DomainModel):
    """The pinned source bytes and normalization behind a prepared dataset."""

    url: NonBlankText
    release_doi: NonBlankText
    format: Literal["bdf_csv"]
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalization: NonBlankText


class BatteryArchiveUpstream(DomainModel):
    """Archive identifiers do not imply a known manufacturing batch or design."""

    format: Literal["battery_archive_csv"] = "battery_archive_csv"
    url: NonBlankText
    study_url: NonBlankText
    cell_id: NonBlankText
    test_summary: NonBlankText
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalization: NonBlankText


Upstream = DatasetUpstream | BatteryArchiveUpstream


def archive_cell_id(upstream: Upstream | None) -> str | None:
    return upstream.cell_id if isinstance(upstream, BatteryArchiveUpstream) else None


class DatasetSource(DomainModel):
    """Domain provenance links connecting a dataset to its specimen, test run, and protocol."""

    cell_id: NonBlankText | None = None
    test_run_id: NonBlankText | None = None
    protocol_id: NonBlankText | None = None
    protocol_revision: Revision | None = None
    upstream: Upstream | None = None

    @model_validator(mode="after")
    def _validate_protocol_pair(self) -> Self:
        if (self.protocol_id is None) != (self.protocol_revision is None):
            raise ValueError("protocol_id and protocol_revision must be specified together")
        return self


class RemoteDatasetRef(DatasetKey):
    """Catalog metadata available before a canonical artifact exists."""

    modality: DatasetModality
    origin: DatasetOrigin
    protocol_family: ProtocolFamily
    protocol_id: NonBlankText
    protocol_revision: Revision
    test_run_id: NonBlankText
    upstream: Upstream


class DatasetStorage(DomainModel):
    """Immutable storage location, content digest, schema, and tabular row count."""

    uri: NonBlankText
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_version: NonBlankText
    row_count: int = Field(ge=0, strict=True)


class DatasetRef(DomainModel):
    """Metadata for an external artifact at one immutable dataset revision."""

    dataset_id: NonBlankText
    revision: Revision
    modality: DatasetModality
    origin: DatasetOrigin
    source: DatasetSource = Field(default_factory=DatasetSource)
    storage: DatasetStorage

    @model_validator(mode="after")
    def _validate_origin_links(self) -> Self:
        if self.origin == "simulated" and self.source.test_run_id is not None:
            raise ValueError("test_run_id identifies the physical test that produced a dataset")
        return self
