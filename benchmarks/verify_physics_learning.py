"""Check a locally downloaded study archive and reconstruct its paired metrics."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from battery.data.adapters.eis_aging import CELLS, SHA256
from battery.ml.aging import AgingSpec, evaluate_forecast
from battery.ml.anchored import OperatorStudy
from battery.ml.pilot import Recovery
from battery.ml.recovery_metrics import score


def verify(path: Path) -> dict:
    """Read only JSON and NumPy arrays. Check integrity independently of weight deserialization."""
    with ZipFile(path) as archive:
        record = json.loads(archive.read("manifest.json"))
        expected = {
            "aging.json",
            "inversion.json",
            "Voltage.pt",
            "Jacobian.pt",
            "training.npz",
            "wave.npz",
            "pulse.npz",
        }
        for cell in CELLS:
            expected.add(f"{cell}.npz")
            expected.update(f"{cell}-{model}.pt" for model in ("GRU", "Regularized", "Fade GRU"))
        if (
            sorted(archive.namelist()) != sorted(expected | {"manifest.json"})
            or set(record["sha256"]) != expected
        ):
            raise ValueError("unexpected study artifacts")
        for name in expected:
            if sha256(archive.read(name)).hexdigest() != record["sha256"][name]:
                raise ValueError(f"corrupt artifact {name}")
        measured = json.loads(archive.read("aging.json"))
        spec = AgingSpec.model_validate(measured["settings"])
        if measured["sha256"] != SHA256 or set(measured["folds"]) != set(CELLS):
            raise ValueError("wrong source or incomplete study")
        for cell, fold in measured["folds"].items():
            with np.load(BytesIO(archive.read(f"{cell}.npz")), allow_pickle=False) as data:
                if (
                    sorted(fold["training_cells"]) != sorted(set(CELLS) - {cell})
                    or len(data["actual"]) != fold["forecasts"]
                    or fold["forecasts"] != 401 - spec.history - spec.horizon
                    or set(fold["scores"])
                    != {"GRU", "Regularized", "Fade GRU", "Mean curve", "Mean loss", "Persistence"}
                ):
                    raise ValueError("unexpected fold")
                for model, metrics in fold["scores"].items():
                    replay = evaluate_forecast(data["actual"], data[model], spec)
                    if not np.allclose(
                        list(replay.model_dump().values()),
                        [metrics[k] for k in replay.model_dump()],
                        rtol=1e-7,
                    ):
                        raise ValueError("aging score mismatch")
        inv = json.loads(archive.read("inversion.json"))
        design = OperatorStudy.model_validate(inv["settings"])
        recovered = {}
        for family in ("pulse", "wave"):
            profile = inv["profiles"][family]
            recovered[family] = {}
            for source in ("SPMe", "DFN"):
                rows = [Recovery.model_validate(r) for r in profile["observations"][source]]
                if [r.row for r in rows] != list(range(design.test_draws)) or any(
                    set(r.fits) != {"Voltage", "Jacobian", "Direct SPMe", "Linear"} for r in rows
                ):
                    raise ValueError("missing inverse fits")
                counts = score(rows).model_dump(mode="json")
                if counts != profile["scores"][source]:
                    raise ValueError("inverse score mismatch")
                recovered[family][source] = counts
        return {
            "archive_sha256": sha256(path.read_bytes()).hexdigest(),
            "runtime": {k: v for k, v in record.items() if k != "sha256"},
            "aging": measured,
            "scores": recovered,
            "timing": inv["timing"],
            "operator": inv["settings"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(verify(parser.parse_args().archive), indent=2, allow_nan=False))
