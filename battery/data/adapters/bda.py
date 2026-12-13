"""Normalize the pinned BDA Faraday release and prepare it in a verified local cache."""

from collections.abc import Callable
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.request import urlopen

import polars as pl

from battery.data.adapters.bdf import scan_bdf_cycling
from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.repository import DatasetPreparationError
from battery.data.validation import CURRENT_COLUMN, CYCLING_SCHEMA_VERSION, validate_cycling_data
from battery.domain.dataset import (
    DatasetRef,
    DatasetSource,
    DatasetStorage,
    DatasetUpstream,
    RemoteDatasetRef,
)
from battery.domain.protocol import Protocol, TestRun

RELEASE_DOI = "10.5281/zenodo.22230066"
RECORD_URL = "https://zenodo.org/records/22230066"
FARADAY_RATE_SHA256 = "1c89d3d71da8359e7789cc274ff1874cc4a691c9212051a26e321721d0941d8f"
FARADAY_RAW_SHA256 = "650e7f9ac5217b4db158047e50b6b464100b13f4859002421114edebca629b35"
FARADAY_RATE_FILENAME = "faraday__lg-INR21700M50-2019-002__2019-06-02__rate__25degC__maccor.bdf.csv"
FARADAY_RATE_RECIPE = "Rate-capability cycling on an LG INR21700-M50 cell at 25 °C."
_FARADAY_DISCHARGE_STEPS = (2, 7, 12, 17, 22)
_FARADAY_ROW_COUNT = 6313
_MAX_DOWNLOAD_BYTES = 1024 * 1024
_FARADAY_NORMALIZATION = (
    f"Restored negative discharge current for steps {_FARADAY_DISCHARGE_STEPS} "
    f"using raw Maccor Md in Zenodo 18986774, SHA-256 {FARADAY_RAW_SHA256}. "
    "Presence of the exact BDF release digest is required for this correction."
)


def faraday_upstream(content_sha256: str) -> DatasetUpstream:
    """Describe the source bytes used for Faraday revision 2."""
    return DatasetUpstream(
        url=f"{RECORD_URL}/files/{FARADAY_RATE_FILENAME}?download=1",
        release_doi=RELEASE_DOI,
        format="bdf_csv",
        content_sha256=content_sha256,
        normalization=_FARADAY_NORMALIZATION,
    )


def normalize_faraday_current(frame: pl.DataFrame) -> pl.DataFrame:
    """Restore polarity after the caller verifies the exact Faraday source digest."""
    # Raw Maccor Md identifies these unsigned BDF currents as discharge.
    return frame.with_columns(
        pl.when(pl.col("step_count").is_in(_FARADAY_DISCHARGE_STEPS))
        .then(-pl.col(CURRENT_COLUMN))
        .otherwise(pl.col(CURRENT_COLUMN))
        .alias(CURRENT_COLUMN)
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _download(url: str, file: Path) -> None:
    # The caller owns the pinned provider URL, and limits the maximum response size.
    with urlopen(url, timeout=30) as response, file.open("wb") as stream:
        payload = response.read(_MAX_DOWNLOAD_BYTES + 1)
        if len(payload) > _MAX_DOWNLOAD_BYTES:
            raise ValueError("BDA release file exceeds the download size limit")
        stream.write(payload)


class BdaFaradaySource:
    """One operator-enabled BDA release, with no network access during discovery."""

    def __init__(self, root: Path, *, download: Callable[[str, Path], None] = _download) -> None:
        self._root = root
        self._download = download
        self._lock = Lock()
        self._dataset = RemoteDatasetRef(
            dataset_id="bda-faraday-rate",
            revision=2,
            modality="cycling",
            origin="experimental",
            protocol_family="rate_capability",
            protocol_id="bda-faraday-rate",
            protocol_revision=1,
            test_run_id="bda-faraday-rate-run",
            upstream=faraday_upstream(FARADAY_RATE_SHA256),
        )
        self._directory = root / f"faraday-r2-{FARADAY_RATE_SHA256}"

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
            or dataset.storage.row_count != _FARADAY_ROW_COUNT
            or dataset.storage.uri != self._artifact_uri()
            or repo.get_protocol(descriptor.protocol_id, descriptor.protocol_revision).family
            != descriptor.protocol_family
        ):
            raise ValueError("Cached catalog does not match the pinned BDA dataset")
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
        with TemporaryDirectory(prefix=".faraday-", dir=self._root) as temporary:
            staging = Path(temporary)
            raw = staging / FARADAY_RATE_FILENAME
            self._download(self.dataset.upstream.url, raw)
            if _sha256(raw) != self.dataset.upstream.content_sha256:
                raise ValueError("Source SHA-256 mismatch for the pinned BDA release")
            frame = normalize_faraday_current(scan_bdf_cycling(raw).collect())
            row_count = validate_cycling_data(frame.lazy())
            if row_count != _FARADAY_ROW_COUNT:
                raise ValueError("Source row count mismatch for the pinned BDA release")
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
                protocols=(
                    Protocol(
                        protocol_id=descriptor.protocol_id,
                        revision=descriptor.protocol_revision,
                        name="Faraday Institution rate capability",
                        family=descriptor.protocol_family,
                        target_temperature_c=25.0,
                        procedure_ref=f"{RECORD_URL}/files/datasets.json?download=1",
                        recipe_summary=FARADAY_RATE_RECIPE,
                    ),
                ),
                test_runs=(
                    TestRun(
                        run_id=descriptor.test_run_id,
                        protocol_id=descriptor.protocol_id,
                        protocol_revision=descriptor.protocol_revision,
                        status="unknown",
                    ),
                ),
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
