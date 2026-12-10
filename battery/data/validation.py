"""Column and value checks for the canonical cycling.v1 table."""

import polars as pl

CYCLING_SCHEMA_VERSION = "cycling.v1"
TIME_COLUMN = "test_time_second"
VOLTAGE_COLUMN = "voltage_volt"
CURRENT_COLUMN = "current_ampere"

CYCLING_REQUIRED_COLUMNS = {
    TIME_COLUMN: pl.Float64,
    VOLTAGE_COLUMN: pl.Float64,
    CURRENT_COLUMN: pl.Float64,
}
CYCLING_OPTIONAL_COLUMNS = {
    "cycle_count": pl.Int32,
    "step_count": pl.Int32,
    "ambient_temperature_celsius": pl.Float64,
    "charging_capacity_ah": pl.Float64,
    "discharging_capacity_ah": pl.Float64,
}


def validate_cycling_schema(schema: pl.Schema) -> None:
    """Require the expected dtypes and permit additional measurement channels."""
    missing = sorted(CYCLING_REQUIRED_COLUMNS.keys() - schema.keys())
    if missing:
        raise ValueError(f"missing required cycling columns: {', '.join(missing)}")

    expected = CYCLING_REQUIRED_COLUMNS | CYCLING_OPTIONAL_COLUMNS
    mismatches = [
        f"{name} must be {dtype}, got {schema[name]}"
        for name, dtype in expected.items()
        if name in schema and schema[name] != dtype
    ]
    if mismatches:
        raise ValueError("invalid cycling column types: " + ", ".join(mismatches))


def validate_cycling_data(data: pl.LazyFrame) -> int:
    """Validate required column values and return the actual row count."""
    validate_cycling_schema(data.collect_schema())
    time = pl.col(TIME_COLUMN)
    metrics = data.select(
        pl.len().alias("row_count"),
        *(
            (~pl.col(name).is_finite()).fill_null(True).any().alias(name)
            for name in CYCLING_REQUIRED_COLUMNS
        ),
        (time < 0).any().alias("negative_time"),
        (time.diff() < 0).any().alias("decreasing_time"),
    ).collect()
    invalid = [name for name in CYCLING_REQUIRED_COLUMNS if metrics.item(0, name)]
    if invalid:
        raise ValueError(f"null or non-finite cycling values in: {', '.join(invalid)}")
    if metrics.item(0, "negative_time") or metrics.item(0, "decreasing_time"):
        raise ValueError("test_time_second must be non-negative and non-decreasing")
    return int(metrics.item(0, "row_count"))
