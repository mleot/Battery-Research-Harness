"""Read BDF cycling files with canonical machine-readable headers."""

import csv
from pathlib import Path

import polars as pl

from battery.data.validation import (
    CYCLING_OPTIONAL_COLUMNS,
    CYCLING_REQUIRED_COLUMNS,
    validate_cycling_schema,
)

_CYCLING_DTYPES = CYCLING_REQUIRED_COLUMNS | CYCLING_OPTIONAL_COLUMNS


def scan_bdf_cycling(source: Path) -> pl.LazyFrame:
    """Read BDF columns in source order and align known dtypes for cycling.v1."""
    if source.name.endswith(".bdf.csv"):
        with source.open(encoding="utf-8-sig", newline="") as stream:
            columns = next(csv.reader(stream), [])
        if not columns:
            raise ValueError(f"BDF CSV has no header: {source}")
        if len(set(columns)) != len(columns):
            raise ValueError(f"BDF CSV has duplicate column names: {source}")
        overrides = {
            column: _CYCLING_DTYPES[column] for column in columns if column in _CYCLING_DTYPES
        }
        data = pl.scan_csv(source, schema_overrides=overrides, infer_schema_length=None, glob=False)
    elif source.name.endswith(".bdf.parquet"):
        data = _scan_parquet(source)
    else:
        raise ValueError(f"expected a .bdf.csv or .bdf.parquet file: {source}")
    validate_cycling_schema(data.collect_schema())
    return data


def _scan_parquet(source: Path) -> pl.LazyFrame:
    data = pl.scan_parquet(source, glob=False)
    schema = data.collect_schema()
    casts = []
    for name, dtype in _CYCLING_DTYPES.items():
        actual = schema.get(name)
        if actual is None or actual == dtype:
            continue
        if dtype == pl.Int32 and not actual.is_integer():
            raise ValueError(f"{name} must have an integer dtype in BDF, got {actual}")
        if not actual.is_numeric():
            raise ValueError(f"{name} must have a numeric dtype in BDF, got {actual}")
        casts.append(pl.col(name).cast(dtype, strict=True))
    return data.with_columns(casts)
