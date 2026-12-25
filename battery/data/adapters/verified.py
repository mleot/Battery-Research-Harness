"""Shared verified cache for operator-configured cycling sources."""

from collections.abc import Callable
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.repository import DatasetPreparationError
from battery.data.validation import CYCLING_SCHEMA_VERSION, validate_cycling_data
from battery.domain.dataset import (
    DatasetRef,
    DatasetSource,
    DatasetStorage,
    RemoteDatasetRef,
)
from battery.domain.protocol import Protocol, TestRun


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class VerifiedCyclingSource:
    """Stage one pinned CSV, validate it, then atomically publish a Parquet catalog."""

    def __init__(
        self,
        directory: Path,
        *,
        dataset: RemoteDatasetRef,
        protocol: Protocol,
        download: Callable[[str, Path], None],
        normalize: Callable[[Path], pl.DataFrame],
        filename: str,
        expected_rows: int | None = None,
    ) -> None:
        self._directory = directory
        self._root = directory.parent
        self._dataset = dataset
        self._protocol = protocol
        self._download = download
        self._normalize = normalize
        self._filename = filename
        self._expected_rows = expected_rows
        self._lock = Lock()

    @property
    def dataset(self) -> RemoteDatasetRef:
        return self._dataset

    def is_cached(self) -> bool:
        return (self._directory / "catalog.json").is_file()

    def prepare(self) -> LocalParquetRepository:
        """Verify a warm artifact, or stage and publish a verified cold result."""
        with self._lock:
            try:
                if not self._directory.exists():
                    self._materialize()
                return self._open_verified(self._directory)
            except (OSError, ValueError, KeyError, pl.exceptions.PolarsError) as error:
                raise DatasetPreparationError(
                    f"Could not prepare {self.dataset.dataset_id} revision {self.dataset.revision}: {error}"
                ) from error

    def _open_verified(self, directory: Path) -> LocalParquetRepository:
        repo = LocalParquetRepository(directory)
        descriptor = self.dataset
        dataset = repo.get_dataset(descriptor.dataset_id, descriptor.revision)
        if (
            dataset.source != self._dataset_source()
            or dataset.modality != descriptor.modality
            or dataset.origin != descriptor.origin
            or (
                self._expected_rows is not None and dataset.storage.row_count != self._expected_rows
            )
            or dataset.storage.row_count == 0
            or dataset.storage.uri != self._artifact_uri()
            or repo.get_protocol(descriptor.protocol_id, descriptor.protocol_revision)
            != self._protocol
            or repo.get_test_run(descriptor.test_run_id) != self._run()
        ):
            raise ValueError("Cached catalog does not match the pinned cycling dataset")
        repo.verify_dataset(dataset)
        return repo

    def _dataset_source(self) -> DatasetSource:
        descriptor = self.dataset
        return DatasetSource(
            test_run_id=descriptor.test_run_id,
            protocol_id=descriptor.protocol_id,
            protocol_revision=descriptor.protocol_revision,
            upstream=descriptor.upstream,
        )

    def _artifact_uri(self) -> str:
        return f"{self.dataset.protocol_family}/{self.dataset.dataset_id}.parquet"

    def _materialize(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".cycling-", dir=self._root) as temporary:
            staging = Path(temporary)
            raw = staging / self._filename
            self._download(self.dataset.upstream.url, raw)
            if _sha256(raw) != self.dataset.upstream.content_sha256:
                raise ValueError("Source SHA-256 mismatch for the pinned cycling release")
            frame = self._normalize(raw)
            row_count = validate_cycling_data(frame.lazy())
            if not row_count or (
                self._expected_rows is not None and row_count != self._expected_rows
            ):
                raise ValueError("Source row count mismatch for the pinned cycling release")
            prepared = staging / "prepared"
            artifact_uri = self._artifact_uri()
            artifact = prepared / artifact_uri
            artifact.parent.mkdir(parents=True)
            frame.write_parquet(artifact, compression="zstd")
            descriptor = self.dataset
            catalog = ParquetCatalog(
                datasets=(
                    DatasetRef(
                        dataset_id=descriptor.dataset_id,
                        revision=descriptor.revision,
                        modality=descriptor.modality,
                        origin=descriptor.origin,
                        source=self._dataset_source(),
                        storage=DatasetStorage(
                            uri=artifact_uri,
                            content_sha256=_sha256(artifact),
                            schema_version=CYCLING_SCHEMA_VERSION,
                            row_count=row_count,
                        ),
                    ),
                ),
                protocols=(self._protocol,),
                test_runs=(self._run(),),
            )
            (prepared / "catalog.json").write_text(
                catalog.model_dump_json(indent=2), encoding="utf-8"
            )
            self._open_verified(prepared)
            # Concurrent processes may stage the same source. A complete non-empty
            # destination cannot be replaced by rename. prepare verifies the winner.
            try:
                prepared.rename(self._directory)
            except OSError:
                if not self._directory.is_dir():
                    raise

    def _run(self) -> TestRun:
        return TestRun(
            run_id=self.dataset.test_run_id,
            protocol_id=self.dataset.protocol_id,
            protocol_revision=self.dataset.protocol_revision,
            status="unknown",
        )
