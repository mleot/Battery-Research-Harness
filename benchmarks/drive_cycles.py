"""Reproduce a whole-cell holdout with Yao's TU Berlin LG M50LT measurements."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import polars as pl

from battery.domain.protocol import ProtocolProgram
from battery.ml import drive_cycles
from battery.ml.drive_cycles import (
    HORIZON_S,
    INITIAL_STEP_S,
    Cell,
    DriveMeasurement,
    DriveStart,
    fit_drives,
    predict_holdout,
)
from battery.ml.replay import VoltageSamples, score_voltage
from battery.simulation.calibration import FULL
from battery.simulation.models import ModelSpec

DOI = "10.14279/depositonce-21133"
URL = "https://api-depositonce.tu-berlin.de/server/api/core/bitstreams/2bfee573-3db8-4701-8faf-3a7251da442b/content"
ARCHIVE_BYTES = 1097598148
# Pin exactly the 12 split profiles at 25 C and the ZIP central directory.
PARTS = (
    (
        "tu-25.bin",
        713324345,
        765079265,
        "b7fe40e737092c5558adc03835640dbbb87d8cacdb835b1b56671b1258e26104",
    ),
    (
        "tu-tail.zip",
        1097532612,
        ARCHIVE_BYTES,
        "441d788caa2385fa8ed23a72616d9ea26c5817f34fc925810d44da920933c382",
    ),
)
# Whole-cell assignments in the publisher's Readme.md, in test order.
PROFILES: dict[Cell, tuple[str, ...]] = {
    "NMC063": ("1_BCDC", "2_LA92", "3_HHDDT", "8_IM"),
    "NMC068": ("4_CSHVC", "5_FTP-72", "6_FTP-75", "7_HWFET"),
    "NMC069": ("9_US06", "10_PDTCB", "11_PDMHC", "12_OCTBC"),
}
DIRECTORY = "Lithium-Ion Battery Drive Cycle Dataset/1_split/JY_SOC_25deg/"


def verified_range(cache: Path, part: tuple[str, int, int, str], download: bool) -> bytes:
    if part not in PARTS:
        raise ValueError("unknown TU Berlin archive range")
    name, start, stop, digest = part
    path = cache / name
    size = stop - start
    if path.exists():
        if path.stat().st_size != size:
            raise ValueError("wrong size for archived drive samples")
        data = path.read_bytes()
    elif download:
        request = Request(URL, headers={"Range": f"bytes={start}-{stop - 1}"})
        with urlopen(request, timeout=90) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range")
                != f"bytes {start}-{stop - 1}/{ARCHIVE_BYTES}"
            ):
                raise ValueError("expected the exact TU Berlin archive range")
            data = response.read(size + 1)
    else:
        raise FileNotFoundError(f"missing {path}. Pass --download to fetch the pinned data")
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError("unexpected TU Berlin archive digest")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(data)
    return data


def extract(raw: bytes, cell: Cell, name: str) -> tuple[DriveMeasurement, float]:
    if name not in PROFILES[cell]:
        raise ValueError("wrong cell assignment")
    # Preserve the command-edge samples. The publisher's preprocessed folder resamples them.
    frame = pl.read_csv(raw, columns=["Time", "Current", "Voltage"], n_rows=16000)
    t, i, v = (frame[key].to_numpy() for key in ("Time", "Current", "Voltage"))
    if not len(t) or t[0] != 0 or not np.isfinite([t, i, v]).all() or np.any(np.diff(t) <= 0):
        raise ValueError("invalid time series")
    onsets = np.flatnonzero(i < -0.1)
    if not len(onsets) or not onsets[0]:
        raise ValueError("missing discharge onset")
    start = int(onsets[0]) - 1
    # Omit leading idle time only. Bound absolute charge before treating the initial state as full.
    prefix = abs(i[: start + 1])
    skipped_ah = np.sum(np.diff(t[: start + 1]) * (prefix[1:] + prefix[:-1])) / 7200
    if skipped_ah > 0.001 or max(prefix) > 0.1:
        raise ValueError("non-idle prehistory")
    mask = (t >= t[start]) & (t <= t[start] + HORIZON_S)
    program = ProtocolProgram(
        protocol_id=name, revision=1, time_s=t[mask] - t[start], current_a=i[mask]
    )
    drive = DriveStart(
        cell=cell,
        family="LG_M50LT",
        ambient_c=25,
        preceding_rest_s=7200,
        source_sha256=sha256(raw).hexdigest(),
        program=program,
    )
    return DriveMeasurement(
        drive=drive, observed=VoltageSamples(time_s=program.time_s, voltage_v=v[mask])
    ), float(t[start])


def read(archive: ZipFile, cell: Cell, name: str) -> tuple[DriveMeasurement, float]:
    raw = archive.read(f"{DIRECTORY}{name}_25deg_raw.csv")
    return extract(raw, cell, name)


def evaluate(archive: ZipFile) -> dict:
    training = tuple(read(archive, "NMC063", name) for name in PROFILES["NMC063"])
    fitted = fit_drives(tuple(case for case, _ in training))
    rows = []
    for cell in ("NMC068", "NMC069"):
        for name in PROFILES[cell]:
            entry = dict(cell=cell, profile=name)
            rows.append(entry)
            try:
                case, start_s = read(archive, cell, name)
                pred = predict_holdout(fitted, case.drive, allow_peak_extrapolation=True)
            except ValueError as exc:
                entry["excluded"] = str(exc)
                continue
            entry.update(
                source_sha256=case.drive.source_sha256,
                start_s=start_s,
                peak_a=-min(case.drive.program.current_a),
                above_training_peak=pred.above_training_peak,
            )
            for mode in ("spme", "bias_only", "static", "dynamic"):
                score = score_voltage(case.observed, pred.time_s, getattr(pred, mode + "_v"))
                entry[mode] = score.model_dump()
            entry["improves_by_10pct"] = entry["dynamic"]["rmse_mv"] <= 0.9 * min(
                entry["spme"]["rmse_mv"], entry["static"]["rmse_mv"]
            )
            entry["passes"] = entry["improves_by_10pct"] and not pred.above_training_peak
    return dict(
        dataset=dict(
            author="Jiaqi Yao",
            title="Lithium-Ion Battery Drive Cycle Dataset",
            publisher="Technische Universität Berlin",
            doi=DOI,
            license="CC BY 4.0",
            url=URL,
            ranges=PARTS,
        ),
        method_sha256=sha256(
            Path(drive_cycles.__file__).read_bytes() + Path(__file__).read_bytes()
        ).hexdigest(),
        model=ModelSpec().model_dump(),
        parameter_set="Chen2020",
        initial_step_s=INITIAL_STEP_S,
        initial_soc=FULL,
        ambient_c=25,
        horizon_s=HORIZON_S,
        training=[
            dict(
                profile=case.drive.program.protocol_id,
                count=len(case.observed.time_s),
                start_s=start_s,
                peak_a=-min(case.drive.program.current_a),
            )
            for case, start_s in training
        ],
        fitted=fitted.model_dump(),
        held_out=rows,
        passes_all_profiles=len(rows) == 8 and all(r.get("passes", False) for r in rows),
    )


def run(cache: Path, *, download: bool = False) -> dict:
    # Reconstruct the two verified ranges at their original offsets in a sparse temporary file.
    # Open only known members, without extracting paths or downloading unrelated temperatures.
    with TemporaryFile() as file:
        for part in PARTS:
            file.seek(part[1])
            file.write(verified_range(cache, part, download))
        with ZipFile(file) as archive:
            return evaluate(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.cache, download=args.download), indent=2, allow_nan=False))
