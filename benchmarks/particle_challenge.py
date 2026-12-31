"""Independent switching-current challenge and coverage of the two default guards."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from battery.ml.particle import (
    RADII,
    operator_field,
    reference_field,
    surface_nmapes,
    switching_currents,
)
from battery.ml.particle_prediction import ParticleSpec, assess_candidate
from battery.tools.citations import citation_records
from benchmarks.state_fit import digest


def prepare(root: Path) -> None:
    currents = switching_currents(24, 9041)
    with ProcessPoolExecutor(4) as pool:
        surface = np.stack([v[-1] for v in pool.map(reference_field, currents)])
    with (root / "switching.npz").open("xb") as f:
        np.savez_compressed(f, current=currents, surface=surface)


def evaluate(root: Path) -> dict:
    with np.load(root / "switching.npz", allow_pickle=False) as archive:
        current = archive["current"]
        if not np.array_equal(current, switching_currents(24, 9041)):
            raise ValueError("unexpected challenge profiles")
        ref = archive["surface"]
    defaults = ParticleSpec(time_s=(0, 600), current_a=(0, 0))
    rows = []
    for prefix, scale in (("", 0), ("", 1), ("control-", 1)):
        path = root / f"{prefix}particle.npz"
        expected = json.loads((root / f"{prefix}report.json").read_text())["export"]
        if digest(path) != expected:
            raise ValueError("unexpected export")
        for mode in ("physics", "data", "hybrid"):
            key = f"{scale}.{mode}."
            with np.load(path, allow_pickle=False) as archive:
                model = {k.removeprefix(key): archive[k] for k in archive if k.startswith(key)}
                members = operator_field(model, float(archive["initial"]), current, RADII)
            checks = [assess_candidate(members[:, j], c, defaults) for j, c in enumerate(current)]
            accepted = np.array([not reasons for _, _, _, reasons in checks])
            error = surface_nmapes(np.stack([field[-1] for field, _, _, _ in checks]), ref)
            rows.append(
                dict(
                    export=expected,
                    length=(1.0, 0.1)[scale],
                    control=bool(prefix),
                    mode=mode,
                    raw_mean_percent=error.mean(),
                    accepted=int(accepted.sum()),
                    accepted_mean_percent=error[accepted].mean() if accepted.any() else None,
                    accepted_worst_percent=error[accepted].max() if accepted.any() else None,
                )
            )
    return dict(
        citations=citation_records("particle"),
        challenge=digest(root / "switching.npz"),
        seed=9041,
        count=len(current),
        max_spread_mol_m3=defaults.max_spread_mol_m3,
        max_inventory_error_mol_m3=defaults.max_inventory_error_mol_m3,
        results=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root)
    else:
        print(json.dumps(evaluate(args.root), indent=2, allow_nan=False))
