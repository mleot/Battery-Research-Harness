"""Generate a multi-cell, multi-protocol synthetic Parquet benchmark."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
from math import ceil, exp, expm1, tau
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
from battery.domain.protocol import Protocol, ProtocolFamily

_TEMPERATURE_C = 25.0
_BASELINE_OCV_V = 3.75
_CYCLING_COLUMNS = {
    TIME_COLUMN: pl.Float64,
    VOLTAGE_COLUMN: pl.Float64,
    CURRENT_COLUMN: pl.Float64,
    "cycle_count": pl.Int32,
    "step_count": pl.Int32,
    "ambient_temperature_celsius": pl.Float64,
    "charging_capacity_ah": pl.Float64,
    "discharging_capacity_ah": pl.Float64,
}


@dataclass(frozen=True)
class Circuit:
    """Synthetic capacity and single-RC circuit parameters for one specimen."""

    capacity_ah: float
    r0_ohm: float
    r1_ohm: float
    tau_s: float
    fade_per_cycle: float


@dataclass(frozen=True)
class Step:
    """A constant-current interval with a linear change in open-circuit voltage."""

    cycle: int
    duration_s: float
    current_a: float
    initial_ocv_v: float
    final_ocv_v: float


def _cycling_frame(circuit: Circuit, steps: list[Step], sample_interval_s: float) -> pl.DataFrame:
    rows = []
    start_s = charge_ah = discharge_ah = polarization_v = 0.0
    for step_number, step in enumerate(steps, start=1):
        steady_polarization_v = step.current_a * circuit.r1_ohm
        offsets = [
            sample * sample_interval_s
            for sample in range(ceil(step.duration_s / sample_interval_s))
        ]
        if step_number == len(steps):
            offsets.append(step.duration_s)
        for offset_s in offsets:
            ocv = step.initial_ocv_v + (
                (step.final_ocv_v - step.initial_ocv_v) * offset_s / step.duration_s
            )
            transient = exp(-offset_s / circuit.tau_s)
            voltage = (
                ocv
                + step.current_a * circuit.r0_ohm
                + steady_polarization_v * (1 - transient)
                + polarization_v * transient
            )
            charge_delta = max(step.current_a, 0.0) * offset_s / 3600
            discharge_delta = max(-step.current_a, 0.0) * offset_s / 3600
            rows.append(
                (
                    start_s + offset_s,
                    voltage,
                    step.current_a,
                    step.cycle,
                    step_number,
                    _TEMPERATURE_C,
                    charge_ah + charge_delta,
                    discharge_ah + discharge_delta,
                )
            )
        remaining = exp(-step.duration_s / circuit.tau_s)
        polarization_v = steady_polarization_v * (1 - remaining) + polarization_v * remaining
        charge_ah += max(step.current_a, 0.0) * step.duration_s / 3600
        discharge_ah += max(-step.current_a, 0.0) * step.duration_s / 3600
        start_s += step.duration_s

    return pl.DataFrame(rows, schema=_CYCLING_COLUMNS, orient="row")


def _pulse_steps() -> list[Step]:
    voltage = _BASELINE_OCV_V
    return [
        Step(1, duration, current, voltage, voltage)
        for duration, current in ((5.0, 0.0), (15.0, -1.5), (10.0, 0.0))
    ]


def _full_cycle(
    cycle: int, capacity_ah: float, charge_current_a: float, discharge_current_a: float
) -> tuple[Step, ...]:
    low_v, high_v = 3.2, 4.0
    return (
        Step(cycle, 3600 * capacity_ah / charge_current_a, charge_current_a, low_v, high_v),
        Step(cycle, 120.0, 0.0, high_v, high_v),
        Step(cycle, 3600 * capacity_ah / discharge_current_a, -discharge_current_a, high_v, low_v),
        Step(cycle, 120.0, 0.0, low_v, low_v),
    )


def _impedance_frame(circuit: Circuit) -> pl.DataFrame:
    corner_hz = 1 / (tau * circuit.tau_s)
    frequencies_hz = sorted({corner_hz, *(10 ** (-2 + 6 * index / 60) for index in range(61))})
    impedance = [
        circuit.r0_ohm + circuit.r1_ohm / (1 + 1j * tau * frequency * circuit.tau_s)
        for frequency in frequencies_hz
    ]
    return pl.DataFrame(
        {
            "frequency_hertz": frequencies_hz,
            "real_impedance_ohm": [value.real for value in impedance],
            "imaginary_impedance_ohm": [value.imag for value in impedance],
            "ambient_temperature_celsius": [_TEMPERATURE_C] * len(frequencies_hz),
        },
        schema_overrides={"frequency_hertz": pl.Float64},
    )


def _make_design(index: int) -> CellDesign:
    return CellDesign(
        design_id=f"suite-design-{index}",
        revision=1,
        form_factor="pouch",
        negative_electrode=ElectrodeDesign(material_id=f"synthetic-negative-{index}"),
        positive_electrode=ElectrodeDesign(material_id="synthetic-positive"),
        nominal_capacity_ah=2.1 + 0.2 * index,
        voltage_limits_v=(2.8, 4.2),
    )


def _write_artifact(root: Path, cell: Cell, protocol: Protocol, frame: pl.DataFrame) -> DatasetRef:
    file_path = Path("datasets", protocol.family, f"{cell.cell_id}.parquet")
    artifact = root / file_path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(artifact, compression="zstd")
    with artifact.open("rb") as data:
        digest = file_digest(data, "sha256").hexdigest()
    return DatasetRef(
        dataset_id=f"{cell.cell_id}-{protocol.family}",
        revision=1,
        modality="impedance" if protocol.family == "eis" else "cycling",
        origin="simulated",
        source=DatasetSource(
            cell_id=cell.cell_id,
            protocol_id=protocol.protocol_id,
            protocol_revision=protocol.revision,
        ),
        storage=DatasetStorage(
            uri=file_path.as_posix(),
            content_sha256=digest,
            schema_version="eis.v1" if protocol.family == "eis" else CYCLING_SCHEMA_VERSION,
            row_count=frame.height,
        ),
    )


@dataclass(frozen=True)
class ExpectedValue:
    """A synthetic reference value for a particular dataset and measurement scope."""

    metric: str
    value: float
    unit: str
    cycle_index: int | None = None
    measurement_time_s: float | None = None


def _experiment(
    family: ProtocolFamily, circuit: Circuit, aging_cycles: int
) -> tuple[pl.DataFrame, list[ExpectedValue]]:
    if family == "hppc":
        expected = [
            ExpectedValue(
                "dcr",
                circuit.r0_ohm - circuit.r1_ohm * expm1(-seconds / circuit.tau_s),
                "ohm",
                cycle_index=1,
                measurement_time_s=seconds,
            )
            for seconds in (0.1, 1.0, 10.0)
        ]
        return _cycling_frame(circuit, _pulse_steps(), 0.1), expected

    if family == "eis":
        return _impedance_frame(circuit), [
            ExpectedValue("series_resistance", circuit.r0_ohm, "ohm"),
            ExpectedValue("polarization_resistance", circuit.r1_ohm, "ohm"),
            ExpectedValue("corner_frequency", 1 / (tau * circuit.tau_s), "Hz"),
        ]

    if family == "rate_capability":
        conditions = [
            (rate, circuit.capacity_ah * factor)
            for rate, factor in ((0.5, 0.99), (1.0, 0.96), (2.0, 0.89))
        ]
    elif family == "aging":
        conditions = [
            (1.0, circuit.capacity_ah * (1 - circuit.fade_per_cycle) ** cycle)
            for cycle in range(aging_cycles)
        ]
    else:
        raise ValueError(f"unsupported synthetic protocol: {family}")

    steps = []
    expected = []
    for cycle, (rate, capacity) in enumerate(conditions, start=1):
        steps.extend(
            _full_cycle(cycle, capacity, 0.5 * circuit.capacity_ah, rate * circuit.capacity_ah)
        )
        expected.append(ExpectedValue("discharge_capacity", capacity, "Ah", cycle_index=cycle))
    return _cycling_frame(circuit, steps, 30.0), expected


def write_synthetic_database(
    destination: Path, *, cells_per_design: int = 8, aging_cycles: int = 40
) -> ParquetCatalog:
    """Generate a new catalog, one artifact per cell and protocol, and reference values."""
    if cells_per_design < 1:
        raise ValueError("cells_per_design must be positive")
    if aging_cycles < 1:
        raise ValueError("aging_cycles must be positive")
    destination.mkdir(parents=True, exist_ok=False)
    families: tuple[ProtocolFamily, ...] = ("hppc", "rate_capability", "aging", "eis")
    protocols = tuple(
        Protocol(
            protocol_id=f"suite-{family}",
            revision=1,
            name=f"Synthetic {family.replace('_', ' ')}",
            family=family,
            target_temperature_c=_TEMPERATURE_C,
            procedure_ref="examples/synthetic_database.py",
        )
        for family in families
    )
    designs = tuple(_make_design(index) for index in range(1, 4))
    cells, datasets, expected_rows = [], [], []
    for design_index, design in enumerate(designs, start=1):
        for replicate in range(1, cells_per_design + 1):
            cell = Cell(
                cell_id=f"suite-cell-{design_index}-{replicate:02d}",
                design_id=design.design_id,
                design_revision=design.revision,
                batch_id=f"suite-batch-{design_index}-{1 + (replicate - 1) % 2}",
            )
            cells.append(cell)
            variation = (replicate - (cells_per_design + 1) / 2) / cells_per_design
            circuit = Circuit(
                capacity_ah=design.nominal_capacity_ah * (1 + 0.035 * variation),
                r0_ohm=0.008 + 0.002 * design_index + 0.001 * variation,
                r1_ohm=0.020 + 0.004 * design_index + 0.002 * variation,
                tau_s=1.5 + 0.75 * design_index + 0.25 * variation,
                fade_per_cycle=0.0008 + 0.0004 * design_index + 0.0002 * variation,
            )
            for protocol in protocols:
                frame, values = _experiment(protocol.family, circuit, aging_cycles)
                dataset = _write_artifact(destination, cell, protocol, frame)
                datasets.append(dataset)
                expected_rows.extend(
                    (
                        dataset.dataset_id,
                        value.metric,
                        value.value,
                        value.unit,
                        value.cycle_index,
                        value.measurement_time_s,
                    )
                    for value in values
                )

    catalog = ParquetCatalog(
        designs=designs, cells=tuple(cells), protocols=protocols, datasets=tuple(datasets)
    )
    (destination / "catalog.json").write_text(
        catalog.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    pl.DataFrame(
        expected_rows,
        schema={
            "dataset_id": pl.String,
            "metric": pl.String,
            "value": pl.Float64,
            "unit": pl.String,
            "cycle_index": pl.Int32,
            "measurement_time_s": pl.Float64,
        },
        orient="row",
    ).write_csv(destination / "expected.csv")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for the synthetic suite")
    parser.add_argument("--cells-per-design", type=int, default=8)
    parser.add_argument("--aging-cycles", type=int, default=40)
    args = parser.parse_args()
    catalog = write_synthetic_database(
        args.destination, cells_per_design=args.cells_per_design, aging_cycles=args.aging_cycles
    )
    repository = LocalParquetRepository(args.destination)
    for dataset in repository.list_datasets():
        repository.verify_dataset(dataset)
    total_rows = sum(dataset.storage.row_count for dataset in catalog.datasets)
    print(
        f"{len(catalog.cells)} cells, {len(catalog.datasets)} verified datasets, {total_rows:,} rows"
    )


if __name__ == "__main__":
    main()
