"""Verified adapter for Chen et al. LG M50 raw Maccor files."""

import csv
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from battery.simulation.calibration import CalibrationSpec, Discharge

DOI = "10.5281/zenodo.4032561"
HASHES = {
    "02": "650e7f9ac5217b4db158047e50b6b464100b13f4859002421114edebca629b35",
    "03": "fcc13423786d6044f3ec41b1b278fb1d42ff55018666be743243f7c34b1b98cb",
    "04": "e1cbb60e79911824d5559f12db8e8ecdd4781d077a45f5b1ecbcf103aa271d9e",
}


def read_cell(directory: Path, cell: str, download: bool = False) -> dict[int, Discharge]:
    expected = HASHES[cell]
    path = directory / f"LGM50_cell{cell}.csv"
    if download and not path.exists():
        with urlopen(
            f"https://zenodo.org/records/4032561/files/{path.name}?download=1", timeout=40
        ) as r:
            raw = r.read(1024 * 1024)
        if sha256(raw).hexdigest() != expected:
            raise ValueError("download digest mismatch")
        directory.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(raw)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("unexpected Maccor file revision")
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()[13:]))
    result = {}
    for step in (7, 12, 17, 22):
        discharge = [r for r in rows if int(r["Step"]) == step]
        rest = [r for r in rows if int(r["Step"]) == step - 1]
        if any(r["Md"] != "D" or float(r["Current [A]"]) <= 0 for r in discharge) or any(
            r["Md"] != "R" or float(r["Current [A]"]) != 0 for r in rest
        ):
            raise ValueError("expected unsigned Maccor discharge after a rest")
        times = np.array([float(r["Step Time [s]"]) for r in discharge])
        result[step] = Discharge(
            time_s=times - times[0],
            current_a=[-float(r["Current [A]"]) for r in discharge],
            voltage_v=[float(r["Voltage [V]"]) for r in discharge],
            temperature_c=float(discharge[0]["Temperature Chamber [degC]"]),
            rested_voltage_v=float(rest[-1]["Voltage [V]"]),
            rest_s=float(rest[-1]["Step Time [s]"]),
        )
    return result


def training(directory: Path, download: bool = False, *, cell: str = "02") -> CalibrationSpec:
    traces = read_cell(directory, cell, download)
    return CalibrationSpec(
        cell_id=f"LGM50_cell{cell}", source_sha256=HASHES[cell], slow=traces[7], fast=traces[12]
    )
