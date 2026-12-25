"""Read a local JSON catalog and scan its Parquet artifacts."""

from collections.abc import Callable, Hashable, Iterable
from hashlib import file_digest, sha256
from pathlib import Path
from typing import TypeVar

import polars as pl

from battery.data.validation import (
    CYCLING_SCHEMA_VERSION,
    validate_cycling_data,
    validate_cycling_schema,
)
from battery.domain.base import DomainModel
from battery.domain.cell import Cell, CellDesign
from battery.domain.dataset import DatasetOrigin, DatasetRef, archive_cell_id
from battery.domain.protocol import Protocol, ProtocolFamily, TestRun
from battery.domain.provenance import ArtifactRef
from battery.domain.segment import DataSegment

_Record = TypeVar("_Record")
_Key = TypeVar("_Key", bound=Hashable)


class ParquetCatalog(DomainModel):
    """Metadata stored in catalog.json alongside local, relative artifact paths."""

    designs: tuple[CellDesign, ...] = ()
    cells: tuple[Cell, ...] = ()
    protocols: tuple[Protocol, ...] = ()
    test_runs: tuple[TestRun, ...] = ()
    datasets: tuple[DatasetRef, ...] = ()


def _index_records(
    records: Iterable[_Record], key_for: Callable[[_Record], _Key], name: str
) -> dict[_Key, _Record]:
    indexed = {}
    for record in records:
        key = key_for(record)
        if key in indexed:
            raise ValueError(f"duplicate {name} in catalog: {key!r}")
        indexed[key] = record
    return indexed


class LocalParquetRepository:
    """Read-only access to a catalog snapshot and its immutable artifact files."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve(strict=True)
        catalog = ParquetCatalog.model_validate_json((self._root / "catalog.json").read_bytes())
        self._designs = _index_records(
            catalog.designs, lambda d: (d.design_id, d.revision), "design"
        )
        self._cells = _index_records(catalog.cells, lambda c: c.cell_id, "cell")
        self._protocols = _index_records(
            catalog.protocols, lambda p: (p.protocol_id, p.revision), "protocol"
        )
        self._test_runs = _index_records(catalog.test_runs, lambda r: r.run_id, "test run")
        self._datasets = _index_records(
            catalog.datasets, lambda d: (d.dataset_id, d.revision), "dataset"
        )
        self._validate_catalog_links(catalog)

    def get_cell(self, cell_id: str) -> Cell:
        return self._cells[cell_id]

    def list_cells(
        self,
        *,
        design_id: str | None = None,
        batch_id: str | None = None,
    ) -> tuple[Cell, ...]:
        return tuple(
            cell
            for cell in self._cells.values()
            if (design_id is None or cell.design_id == design_id)
            and (batch_id is None or cell.batch_id == batch_id)
        )

    def get_design(self, design_id: str, revision: int) -> CellDesign:
        return self._designs[(design_id, revision)]

    def get_protocol(self, protocol_id: str, revision: int) -> Protocol:
        return self._protocols[(protocol_id, revision)]

    def list_protocols(self, *, family: ProtocolFamily | None = None) -> tuple[Protocol, ...]:
        return tuple(p for p in self._protocols.values() if family is None or p.family == family)

    def get_test_run(self, run_id: str) -> TestRun:
        return self._test_runs[run_id]

    def list_test_runs(self, *, protocol: Protocol | None = None) -> tuple[TestRun, ...]:
        if protocol is None:
            return tuple(self._test_runs.values())
        return tuple(
            run
            for run in self._test_runs.values()
            if (run.protocol_id, run.protocol_revision) == (protocol.protocol_id, protocol.revision)
        )

    def get_dataset(self, dataset_id: str, revision: int) -> DatasetRef:
        return self._datasets[(dataset_id, revision)]

    def list_datasets(
        self,
        *,
        cell_id: str | None = None,
        design_id: str | None = None,
        protocol_family: ProtocolFamily | None = None,
        test_run_id: str | None = None,
        origin: DatasetOrigin | None = None,
    ) -> tuple[DatasetRef, ...]:
        """Find matching revisions in catalog order without opening artifacts."""
        matching = []
        for dataset in self._datasets.values():
            if origin is not None and dataset.origin != origin:
                continue
            if test_run_id is not None and dataset.source.test_run_id != test_run_id:
                continue
            dataset_cell_id, protocol = self._dataset_context(dataset)
            if (
                cell_id is not None
                and (dataset_cell_id or archive_cell_id(dataset.source.upstream)) != cell_id
            ):
                continue
            if design_id is not None:
                if dataset_cell_id is None:
                    continue
                if self.get_cell(dataset_cell_id).design_id != design_id:
                    continue
            if protocol_family is not None and (
                protocol is None or protocol.family != protocol_family
            ):
                continue
            matching.append(dataset)
        return tuple(matching)

    def scan(self, dataset: DatasetRef) -> pl.LazyFrame:
        """Open a lazy scan and check the declared schema for cycling data."""
        scan = self._scan_path(dataset, self._artifact_path(dataset))
        if dataset.modality == "cycling":
            validate_cycling_schema(scan.collect_schema())
        return scan

    def scan_segment(self, segment: DataSegment) -> pl.LazyFrame:
        """Select the segment in file row order before applying any filters."""
        length = segment.stop_row_exclusive - segment.start_row
        return self.scan(segment.dataset).slice(segment.start_row, length)

    def verify_dataset(self, dataset: DatasetRef) -> None:
        """Read the artifact to verify its digest, row count, and cycling values."""
        path = self._artifact_path(dataset)
        with path.open("rb") as artifact:
            digest = file_digest(artifact, "sha256").hexdigest()
        if digest != dataset.storage.content_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {dataset.dataset_id} revision {dataset.revision}"
            )

        scan = self._scan_path(dataset, path)
        if dataset.modality == "cycling":
            row_count = validate_cycling_data(scan)
        else:
            row_count = scan.select(pl.len()).collect().item()
        if row_count != dataset.storage.row_count:
            raise ValueError(
                f"row count mismatch: catalog has {dataset.storage.row_count}, file has {row_count}"
            )

    def _artifact_path(self, dataset: DatasetRef) -> Path:
        registered = self.get_dataset(dataset.dataset_id, dataset.revision)
        if dataset != registered:
            raise ValueError("dataset reference does not match the catalog revision")

        relative = Path(dataset.storage.uri)
        path = (self._root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self._root):
            raise ValueError(
                f"storage.uri must be relative to the repository: {dataset.storage.uri}"
            )
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _scan_path(self, dataset: DatasetRef, path: Path) -> pl.LazyFrame:
        if (
            dataset.modality == "cycling"
            and dataset.storage.schema_version != CYCLING_SCHEMA_VERSION
        ):
            raise ValueError(
                f"unsupported cycling schema version: {dataset.storage.schema_version}"
            )
        return pl.scan_parquet(path, glob=False)

    def _dataset_context(self, dataset: DatasetRef) -> tuple[str | None, Protocol | None]:
        cell_id = dataset.source.cell_id
        protocol = None
        if dataset.source.protocol_id is not None and dataset.source.protocol_revision is not None:
            protocol = self.get_protocol(
                dataset.source.protocol_id, dataset.source.protocol_revision
            )
        if dataset.source.test_run_id is not None:
            run = self.get_test_run(dataset.source.test_run_id)
            run_protocol = self.get_protocol(run.protocol_id, run.protocol_revision)
            if cell_id is not None and run.cell_id is not None and run.cell_id != cell_id:
                raise ValueError(
                    f"dataset {dataset.dataset_id} and test run {run.run_id} refer to different cells"
                )
            if protocol is not None and protocol != run_protocol:
                raise ValueError(
                    f"dataset {dataset.dataset_id} and test run {run.run_id} refer to different protocols"
                )
            return run.cell_id or cell_id, run_protocol
        return cell_id, protocol

    def _validate_catalog_links(self, catalog: ParquetCatalog) -> None:
        try:
            for cell in catalog.cells:
                self.get_design(cell.design_id, cell.design_revision)
            for run in catalog.test_runs:
                if run.cell_id is not None:
                    self.get_cell(run.cell_id)
                self.get_protocol(run.protocol_id, run.protocol_revision)
            for dataset in catalog.datasets:
                cell_id, _ = self._dataset_context(dataset)
                if cell_id is not None:
                    self.get_cell(cell_id)
        except KeyError as error:
            raise ValueError(f"catalog references missing metadata: {error}") from error


class LocalArtifactStore:
    """Persist serialized analysis artifacts to a local directory with SHA-256 digests."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def write_bytes(
        self,
        *,
        artifact_id: str,
        media_type: str,
        data: bytes,
        schema_version: str | None = None,
    ) -> ArtifactRef:
        if "/" in artifact_id or "\\" in artifact_id or artifact_id in {".", ".."}:
            raise ValueError(f"artifact_id must be a single path segment: {artifact_id!r}")
        extension = _extension_for_media_type(media_type)
        filename = f"{artifact_id}{extension}"
        path = (self._root / filename).resolve()
        if not path.is_relative_to(self._root):
            raise ValueError(f"artifact path escapes store root: {filename}")
        path.write_bytes(data)
        return ArtifactRef(
            artifact_id=artifact_id,
            media_type=media_type,
            uri=filename,
            content_sha256=sha256(data).hexdigest(),
            schema_version=schema_version,
        )


def _extension_for_media_type(media_type: str) -> str:
    if media_type == "application/vnd.apache.parquet":
        return ".parquet"
    if media_type == "application/json":
        return ".json"
    if media_type == "text/csv":
        return ".csv"
    return ".bin"
