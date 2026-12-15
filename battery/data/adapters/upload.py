"""Build an isolated catalog from one bounded, canonical BDF CSV upload."""

from hashlib import file_digest, sha256
from pathlib import Path

from battery.data.adapters.bdf import scan_bdf_cycling
from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.validation import CYCLING_SCHEMA_VERSION, validate_cycling_data
from battery.domain.dataset import DatasetOrigin, DatasetRef, DatasetStorage


def uploaded_catalog(root: Path, payload: bytes, origin: DatasetOrigin) -> LocalParquetRepository:
    source = root / "source.bdf.csv"
    source.write_bytes(payload)
    frame = scan_bdf_cycling(source)
    rows = validate_cycling_data(frame)
    if not rows:
        raise ValueError("empty cycling trace")
    artifact = root / "cycling.parquet"
    frame.collect().write_parquet(artifact)
    with artifact.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    dataset = DatasetRef(
        dataset_id=f"upload-{origin}-{sha256(payload).hexdigest()}",
        revision=1,
        modality="cycling",
        origin=origin,
        storage=DatasetStorage(
            uri=artifact.name,
            content_sha256=digest,
            schema_version=CYCLING_SCHEMA_VERSION,
            row_count=rows,
        ),
    )
    (root / "catalog.json").write_text(ParquetCatalog(datasets=(dataset,)).model_dump_json())
    return LocalParquetRepository(root)
