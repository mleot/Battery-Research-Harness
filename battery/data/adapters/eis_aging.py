"""Read only the six summary and spectrum pairs from Figshare 32578461 v5."""

from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SOURCE = "https://ndownloader.figshare.com/files/71311330"
SHA256 = "7792b0b8636bb17b0bfc396c563cccac8eb6a1d74d0ad438024b0c090a768f44"
SIZE = 250598167
CELLS = tuple(f"B{i}" for i in range(1, 7))


def parse_cell(
    summary: np.ndarray, spectra: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frequency (Hz), health indicators, discharge capacity (Ah), ordered by cycle."""
    cycles = np.arange(1, 401)
    if (
        summary.shape != (400, 9)
        or spectra.shape != (400 * 62, 7)
        or not np.isfinite(summary).all()
        or not np.isfinite(spectra).all()
        or not np.array_equal(summary[:, 0], cycles)
        or np.any(summary[:, 2:4] <= 0)
        or not np.array_equal(spectra[:, 0], np.repeat(cycles, 62))
        or not np.array_equal(spectra[:, 1], np.tile(np.arange(62), 400))
    ):
        raise ValueError("expected 400 ordered positive-capacity cycles and 62 points per spectrum")
    eis = spectra.reshape(400, 62, 7)
    hz = eis[0, :, 2]
    if (
        hz[0] <= 0
        or np.any(np.diff(hz) <= 0)
        or not np.allclose(eis[:, :, 2], hz, rtol=1e-5, atol=0)
    ):
        raise ValueError("inconsistent frequency grid")
    # IR (ohm), peak temperature (C), then real and imaginary impedance (ohm).
    return hz, np.column_stack((summary[:, 3:5], eis[:, :, 5], eis[:, :, 6])), summary[:, 2]


def read_aging(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("rb") as stream:
        if path.stat().st_size != SIZE or file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("wrong Figshare archive size or SHA-256")
        with ZipFile(stream) as archive:

            def read(cell: str, kind: str, header: str) -> np.ndarray:
                with archive.open(f"EIS_aging_dataset_CSV/{kind}/{cell}_{kind}.csv") as f:
                    if f.readline().decode().strip() != header:
                        raise ValueError("unexpected EIS dataset columns")
                    return np.loadtxt(f, delimiter=",")

            records = [
                parse_cell(
                    read(
                        cell,
                        "summary",
                        "Cycle,Cap_ch,Cap_dis,IR,MaxTemp,MinTemp,AvgTemp,ChargeTime_s,DischargeTime_s",
                    ),
                    read(cell, "EIS", "Cycle,DataPoint,f,Mod,Ph,Real,Img"),
                )
                for cell in CELLS
            ]
    hz, x, y = map(np.stack, zip(*records, strict=True))
    if not np.allclose(hz, hz[0], rtol=1e-5, atol=0):
        raise ValueError("cell frequency grids differ")
    return hz[0], x, y
