"""Read-side contract for battery metadata and tabular measurements, plus artifact storage."""

from typing import Protocol as Interface

import polars as pl

from battery.domain.cell import Cell, CellDesign
from battery.domain.dataset import DatasetOrigin, DatasetRef, RemoteDatasetRef
from battery.domain.protocol import Protocol, ProtocolFamily, TestRun
from battery.domain.provenance import ArtifactRef
from battery.domain.segment import DataSegment


class BatteryRepository(Interface):
    """Resolve exact revisions and expose row-ordered, lazy measurement scans."""

    def get_cell(self, cell_id: str) -> Cell: ...

    def list_cells(
        self,
        *,
        design_id: str | None = None,
        batch_id: str | None = None,
    ) -> tuple[Cell, ...]: ...

    def get_design(self, design_id: str, revision: int) -> CellDesign: ...

    def get_protocol(self, protocol_id: str, revision: int) -> Protocol: ...

    def list_protocols(self, *, family: ProtocolFamily | None = None) -> tuple[Protocol, ...]: ...

    def get_test_run(self, run_id: str) -> TestRun: ...

    def list_test_runs(self, *, protocol: Protocol | None = None) -> tuple[TestRun, ...]: ...

    def get_dataset(self, dataset_id: str, revision: int) -> DatasetRef: ...

    def list_datasets(
        self,
        *,
        cell_id: str | None = None,
        design_id: str | None = None,
        protocol_family: ProtocolFamily | None = None,
        test_run_id: str | None = None,
        origin: DatasetOrigin | None = None,
    ) -> tuple[DatasetRef, ...]: ...

    def verify_dataset(self, dataset: DatasetRef) -> None: ...

    def scan(self, dataset: DatasetRef) -> pl.LazyFrame: ...

    def scan_segment(self, segment: DataSegment) -> pl.LazyFrame: ...


class DatasetPreparationError(ValueError):
    """A configured dataset could not be verified or prepared."""


class RemoteDatasetSource(Interface):
    """Advertise a pinned remote revision and prepare it behind the data boundary."""

    @property
    def dataset(self) -> RemoteDatasetRef: ...

    def is_cached(self) -> bool: ...

    def prepare(self) -> BatteryRepository: ...


class ArtifactStore(Interface):
    """Persist serialized analysis tables or manifests and return an ArtifactRef."""

    def write_bytes(
        self,
        *,
        artifact_id: str,
        media_type: str,
        data: bytes,
        schema_version: str | None = None,
    ) -> ArtifactRef: ...
