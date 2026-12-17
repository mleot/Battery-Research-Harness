"""Collect paired prediction, measured replay and inverse evidence without retraining."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml.radii import RadiusPair, RadiusResult, compare_radii
from battery.tools.ensemble import load_ensemble


def report(directory: Path, fits: Path) -> dict:
    manifest, _ = load_ensemble("solid")
    if json.loads((directory / "conditions.json").read_text()) != manifest.model_dump(mode="json"):
        raise ValueError("mismatched calibration")
    verified = json.loads((directory / "verified.json").read_text())
    solid = [r for r in verified if r["mode"] == "solid"]
    if [r["index"] for r in solid] != list(range(72)):
        raise ValueError("expected 72 verified profiles")
    source = json.loads((directory / "measured-control.json").read_text())
    rows = [json.loads((fits / f"case-{i}.json").read_text()) for i in range(16)]
    directions = {}
    for start, name, target in ((0, "pulse", "wave"), (8, "wave", "pulse")):
        pairs = []
        for i in range(start, start + 8):
            row = rows[i]
            if (row["index"], row["source"], row["target"]) != (i, name, target):
                raise ValueError("misaligned trial")
            parsed = {
                m: RadiusResult.model_validate({k: row[m][k] for k in RadiusResult.model_fields})
                for m in ("solid", "spme")
            }
            pairs.append(RadiusPair(truth=row["truth"][2:], **parsed))
        summary = compare_radii(tuple(pairs))
        for mode in ("spme", "solid"):
            errors = [
                r[mode]["transfer_rmse_mv"]
                for r in rows[start : start + 8]
                if "transfer_rmse_mv" in r[mode]
            ]
            summary[mode]["transfer_rmse_mv"] = np.median(errors) if errors else None
        directions[name + "_to_" + target] = summary
    return dict(
        release=manifest.model_dump(),
        solid=solid,
        measured=source,
        directions=directions,
        passed=all(d["passed"] for d in directions.values()),
        inverse=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("fits", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.fits), indent=2, allow_nan=False))
