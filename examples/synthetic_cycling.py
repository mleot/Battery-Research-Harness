"""Generate a deterministic, single-RC pulse test for repository and DCR checks."""

import argparse
from hashlib import file_digest
from math import exp, expm1
from pathlib import Path

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.validation import (
    CURRENT_COLUMN,
    CYCLING_SCHEMA_VERSION,
    TIME_COLUMN,
    VOLTAGE_COLUMN,
)
from battery.domain.cell import Cell, CellDesign, ElectrodeDesign
from battery.domain.dataset import DatasetRef, DatasetSource, DatasetStorage

DATASET_ID = "synthetic-pulse"
PULSE_START = 50
PULSE_STOP = 200
_SAMPLE_HZ = 10
_CURRENT_A = -1.5
_OCV_V = 3.75
_R0_OHM = 0.012
_R1_OHM = 0.034
_TAU_S = 3.0


def _sample(row: int) -> tuple[float, float, int]:
    if row < PULSE_START:
        return _OCV_V, 0.0, 1
    if row < PULSE_STOP:
        elapsed = (row - PULSE_START) / _SAMPLE_HZ
        resistance = _R0_OHM - _R1_OHM * expm1(-elapsed / _TAU_S)
        return _OCV_V + _CURRENT_A * resistance, _CURRENT_A, 2

    pulse_duration = (PULSE_STOP - PULSE_START) / _SAMPLE_HZ
    relaxation_time = (row - PULSE_STOP) / _SAMPLE_HZ
    polarization = -_R1_OHM * expm1(-pulse_duration / _TAU_S)
    return _OCV_V + _CURRENT_A * polarization * exp(-relaxation_time / _TAU_S), 0.0, 3


def write_synthetic_dataset(destination: Path) -> DatasetRef:
    """Write a catalog and Parquet artifact to a new directory."""
    samples = range(30 * _SAMPLE_HZ + 1)
    voltage, current, step = zip(*(_sample(row) for row in samples), strict=True)
    frame = pl.DataFrame(
        {
            TIME_COLUMN: [row / _SAMPLE_HZ for row in samples],
            VOLTAGE_COLUMN: voltage,
            CURRENT_COLUMN: current,
            "cycle_count": [1] * len(samples),
            "step_count": step,
            "ambient_temperature_celsius": [25.0] * len(samples),
        },
        schema_overrides={"cycle_count": pl.Int32, "step_count": pl.Int32},
    )
    destination.mkdir(parents=True, exist_ok=False)
    artifact = destination / "cycling.parquet"
    frame.write_parquet(artifact, compression="zstd")
    with artifact.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()

    design = CellDesign(
        design_id="synthetic-design",
        revision=1,
        form_factor="pouch",
        negative_electrode=ElectrodeDesign(material_id="synthetic-negative"),
        positive_electrode=ElectrodeDesign(material_id="synthetic-positive"),
        nominal_capacity_ah=2.5,
        voltage_limits_v=(2.8, 4.2),
    )
    cell = Cell(
        cell_id="synthetic-cell",
        design_id=design.design_id,
        design_revision=design.revision,
        batch_id="synthetic-batch",
    )
    dataset = DatasetRef(
        dataset_id=DATASET_ID,
        revision=1,
        modality="cycling",
        origin="simulated",
        source=DatasetSource(cell_id=cell.cell_id),
        storage=DatasetStorage(
            uri=artifact.name,
            content_sha256=digest,
            schema_version=CYCLING_SCHEMA_VERSION,
            row_count=frame.height,
        ),
    )
    catalog = ParquetCatalog(designs=(design,), cells=(cell,), datasets=(dataset,))
    (destination / "catalog.json").write_text(
        catalog.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for the synthetic fixture")
    args = parser.parse_args()
    dataset = write_synthetic_dataset(args.destination)
    repository = LocalParquetRepository(args.destination)
    repository.verify_dataset(dataset)
    artifact = args.destination / dataset.storage.uri
    print(f"{artifact}: {dataset.storage.row_count} rows, {artifact.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
