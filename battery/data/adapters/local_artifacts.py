"""Store analysis tables as immutable Parquet files in a local directory."""

from hashlib import file_digest
from pathlib import Path

import polars as pl

from battery.domain.provenance import ArtifactRef

_PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"


class LocalArtifactStore:
    """Write each artifact once under ``root``; URIs are relative to that directory."""

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self._root = root.resolve(strict=True)

    def write_table(
        self, table: pl.DataFrame, *, artifact_id: str, schema_version: str
    ) -> ArtifactRef:
        relative = Path(f"{artifact_id}.parquet")
        path = (self._root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self._root):
            raise ValueError(f"artifact_id must name a path inside the store: {artifact_id}")
        if path.exists():
            raise FileExistsError(f"artifacts are immutable and {relative} already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(path, compression="zstd")
        with path.open("rb") as artifact:
            digest = file_digest(artifact, "sha256").hexdigest()
        return ArtifactRef(
            artifact_id=artifact_id,
            media_type=_PARQUET_MEDIA_TYPE,
            uri=relative.as_posix(),
            content_sha256=digest,
            schema_version=schema_version,
        )
