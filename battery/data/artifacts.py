"""Write-side contract for persisting immutable analysis artifacts."""

from typing import Protocol as Interface

import polars as pl

from battery.domain.provenance import ArtifactRef


class ArtifactStore(Interface):
    """Persist a table once and return a content-addressed reference to it."""

    def write_table(
        self, table: pl.DataFrame, *, artifact_id: str, schema_version: str
    ) -> ArtifactRef: ...
