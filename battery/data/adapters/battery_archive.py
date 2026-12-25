"""Battery Archive time series from an authorized export or the pinned BEEP example."""

import csv
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from typing import Literal
from urllib.request import urlopen

import polars as pl
from pydantic import Field

from battery.data.adapters.verified import VerifiedCyclingSource
from battery.data.validation import CURRENT_COLUMN, TIME_COLUMN, VOLTAGE_COLUMN
from battery.domain.base import DomainModel, NonBlankText
from battery.domain.dataset import BatteryArchiveUpstream, RemoteDatasetRef
from battery.domain.protocol import Protocol

_SAMPLE_URL = (
    "https://raw.githubusercontent.com/TRI-AMDD/beep/"
    "f2b984e4bbf54554d9514c1defc81d09ac2a3dee/tests/test_files/"
    "SNL_18650_LFP_15C_0-100_0.5-1C_a_timeseries.csv"
)
_SAMPLE_SHA = "0c9cfabb3146173fa4c6d41690cf68f55fdbf3d6a5c8ea7d6c825e9b1812c1df"
_SIGN = Literal["charging_positive", "discharging_positive"]
_COLUMNS = {
    "Test_Time (s)": (TIME_COLUMN, 1.0),
    "Test_Time (ms)": (TIME_COLUMN, 0.001),
    "Current (A)": (CURRENT_COLUMN, 1.0),
    "Current (mA)": (CURRENT_COLUMN, 0.001),
    "Voltage (V)": (VOLTAGE_COLUMN, 1.0),
    "Voltage (mV)": (VOLTAGE_COLUMN, 0.001),
    "Cycle_Index": ("cycle_count", 1.0),
    "Charge_Capacity (Ah)": ("charging_capacity_ah", 1.0),
    "Discharge_Capacity (Ah)": ("discharging_capacity_ah", 1.0),
    "Charge_Capacity (mAh)": ("charging_capacity_ah", 0.001),
    "Discharge_Capacity (mAh)": ("discharging_capacity_ah", 0.001),
    "Environment_Temperature (C)": ("ambient_temperature_celsius", 1.0),
    "Cell_Temperature (C)": ("cell_temperature_celsius", 1.0),
}
_REQUIRED = {TIME_COLUMN, CURRENT_COLUMN, VOLTAGE_COLUMN, "cycle_count"}


class ArchiveExport(DomainModel):
    """Operator-supplied pin and attribution for one locally held CSV."""

    csv_path: Path
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cell_id: NonBlankText
    study_url: NonBlankText
    test_summary: NonBlankText
    protocol_family: Literal["aging", "rate_capability", "custom"]
    current_sign: _SIGN


def read_archive_csv(path: Path, *, current_sign: _SIGN) -> pl.DataFrame:
    """Convert explicitly labelled time series to charging-positive cycling.v1."""
    if current_sign not in ("charging_positive", "discharging_positive"):
        raise ValueError("Unsupported current convention")
    try:
        return _read_archive_rows(path, current_sign=current_sign)
    except (csv.Error, UnicodeError, pl.exceptions.PolarsError):
        # Parser errors can include private header text, measurements and local paths.
        raise ValueError("Malformed Battery Archive CSV or invalid numeric field") from None


def _read_archive_rows(path: Path, *, current_sign: _SIGN) -> pl.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, strict=True), [])
    columns = {}
    for name in header:
        if name not in _COLUMNS:
            if name.split(" (")[0] in {key.split(" (")[0] for key in _COLUMNS}:
                raise ValueError("Unsupported unit in Battery Archive header")
            continue
        target, scale = _COLUMNS[name]
        if target in columns:
            raise ValueError(f"Ambiguous columns for {target}")
        if target == CURRENT_COLUMN and current_sign == "discharging_positive":
            scale = -scale
        columns[target] = pl.col(name).cast(pl.Float64) * scale
    if missing := _REQUIRED - columns.keys():
        raise ValueError(f"Missing Battery Archive time series fields: {sorted(missing)}")
    data = pl.scan_csv(path, glob=False, infer_schema=False).select(**columns).collect()
    if any(data[name].null_count() for name in _REQUIRED):
        raise ValueError("Missing required Battery Archive measurement or cycle index")
    if any(series.is_infinite().any() or series.is_nan().any() for series in data):
        raise ValueError("Non-finite Battery Archive measurements")
    cycles = data["cycle_count"]
    if not data.height or (cycles < 0).any() or (cycles != cycles.floor()).any():
        raise ValueError("Expected nonempty nonnegative integral Cycle_Index")
    return data.with_columns(pl.col("cycle_count").cast(pl.Int32))


def _download_sample(url: str, path: Path) -> None:
    with urlopen(url, timeout=60) as response, path.open("wb") as target:
        remaining = 43_288_029
        while chunk := response.read(1024 * 1024):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Battery Archive sample exceeds pinned size")
            target.write(chunk)


class BatteryArchiveSource(VerifiedCyclingSource):
    """One configured local export or the public Sandia example."""

    def __init__(self, root: Path, *, export: ArchiveExport | None = None) -> None:
        if export is None:
            sign = "charging_positive"
            family = "aging"
            url = _SAMPLE_URL
            digest = _SAMPLE_SHA
            study = "https://www.batteryarchive.org/snl_study.html"
            cell = "SNL_18650_LFP_15C_0-100_0.5-1C_a"
            summary = "Sandia 18650 LFP cycling at 15 °C, 0–100% SOC, 0.5C charge and 1C discharge with capacity checks."
            dataset_id = "battery-archive-snl-lfp"
            download = _download_sample
        else:
            sign = export.current_sign
            family = export.protocol_family
            url = "https://www.batteryarchive.org/"
            digest = export.content_sha256
            study = export.study_url
            cell = export.cell_id
            summary = export.test_summary
            identity = export.model_dump_json(exclude={"csv_path"})
            dataset_id = "battery-archive-" + sha256(identity.encode()).hexdigest()

            def download(url: str, path: Path) -> None:
                try:
                    copyfile(export.csv_path, path)
                except OSError as error:
                    raise OSError("Cannot read configured Battery Archive export") from error

        upstream = BatteryArchiveUpstream(
            url=url,
            study_url=study,
            cell_id=cell,
            test_summary=summary,
            content_sha256=digest,
            normalization=f"Battery Archive v1: {sign} to charging_positive, labelled units to s, V, A, Ah and °C. Preserve Cycle_Index.",
        )
        descriptor = RemoteDatasetRef(
            dataset_id=dataset_id,
            revision=1,
            modality="cycling",
            origin="experimental",
            protocol_family=family,
            protocol_id=dataset_id,
            protocol_revision=1,
            test_run_id=f"{dataset_id}-run",
            upstream=upstream,
        )
        super().__init__(
            root / f"{dataset_id}-r1-{digest}",
            dataset=descriptor,
            protocol=Protocol(
                protocol_id=dataset_id,
                revision=1,
                name=f"Battery Archive {cell}",
                family=family,
                procedure_ref=study,
                recipe_summary=summary,
            ),
            download=download,
            filename="timeseries.csv",
            normalize=lambda path: read_archive_csv(path, current_sign=sign),
            expected_rows=465885 if export is None else None,
        )
