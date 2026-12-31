"""Compare matched OKane2022 SPMe controls under repeated synthetic pulse pairs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from battery.simulation import thermal_aging
from battery.simulation.models import ModelSpec
from battery.simulation.thermal_aging import Inventory, ThermalResult, ThermalStudy, run_thermal
from battery.tools.citations import citation_records


def compact(results: dict[str, ThermalResult], digest: str) -> dict:
    reference = results["lumped_coupled"]
    program = reference.spec.protocol()
    times = [sample.time_s for sample in reference.samples]
    cases = {}
    for key, result in results.items():
        if result.spec.protocol() != program or [s.time_s for s in result.samples] != times:
            raise ValueError("dashboard requires a single shared current and time grid")
        if key.startswith("lumped_finer_"):
            continue
        case = result.model_dump(exclude={"samples", "history"})
        for field in Inventory.model_fields:
            if field == "time_s":
                continue
            values = [getattr(s, field) for s in result.samples]
            if all(v is None for v in values):
                case[field] = None
            else:
                case[field] = [float(f"{v:.9g}") for v in values]
        cases[key] = case
    return dict(
        schema_version="thermal-dashboard.v1",
        citations=citation_records("thermal-aging"),
        simulated=True,
        model="SPMe",
        parameters="OKane2022",
        method_sha256=digest,
        time_s=times,
        current_a=np.interp(times, program.time_s, program.current_a).tolist(),
        cases=cases,
    )


def run(dashboard: Path | None = None) -> dict:
    cases = {
        "isothermal": ThermalStudy(thermal="isothermal", mechanisms="none"),
        "isothermal_coupled": ThermalStudy(thermal="isothermal", mechanisms="coupled"),
        "lumped": ThermalStudy(thermal="lumped", mechanisms="none"),
        "lumped_sei": ThermalStudy(thermal="lumped", mechanisms="sei"),
        "lumped_sei_plating": ThermalStudy(thermal="lumped", mechanisms="sei_plating"),
        "lumped_coupled": ThermalStudy(thermal="lumped", mechanisms="coupled"),
        "lumped_stronger_cooling": ThermalStudy(
            thermal="lumped", mechanisms="coupled", heat_transfer_w_m2_k=20
        ),
        "lumped_finer_sampling": ThermalStudy(
            thermal="lumped", mechanisms="coupled", sample_s=0.25
        ),
        "lumped_finer_particles": ThermalStudy(
            thermal="lumped", mechanisms="coupled", particle_points=24
        ),
    }
    results = {key: run_thermal(spec) for key, spec in cases.items()}
    digest = sha256(
        Path(thermal_aging.__file__).read_bytes() + Path(__file__).read_bytes()
    ).hexdigest()
    if dashboard is not None:
        data = json.dumps(compact(results, digest), separators=(",", ":"), allow_nan=False)
        with dashboard.open("x", encoding="utf-8") as file:
            file.write(data + "\n")
    return dict(
        citations=citation_records("thermal-aging"),
        simulated=True,
        model="SPMe",
        pybamm=ModelSpec().backend_version,
        parameters="OKane2022",
        solver=dict(name="IDAKLU", rtol=1e-8, atol=1e-10, points_per_region=20),
        method_sha256=digest,
        protocol=cases["isothermal"].protocol().model_dump(),
        runs={
            key: dict(options=result.spec.options(), **result.model_dump(exclude={"samples"}))
            for key, result in results.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard", type=Path, help="Create a new compact chart dataset")
    print(json.dumps(run(parser.parse_args().dashboard), indent=2, allow_nan=False))
