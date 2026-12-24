"""Generate a fresh SPMe reference and matched direct fits for one diagnostic split."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from battery.domain.base import DomainModel
from battery.domain.parameter import ScalarParameter
from battery.domain.provenance import canonical_config_sha256
from battery.ml.pilot import Family, protocol
from battery.ml.recovery import RecoverySpec
from battery.simulation.inference import ParameterFitResult, fit_parameters
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import SensitivityResult, screen
from battery.simulation.solver import Simulator


class ReferenceDraw(DomainModel):
    truth: tuple[float, ...]
    voltage_v: tuple[float, ...]
    jacobian_v: tuple[tuple[float, ...], ...]
    resolution: SensitivityResult
    fits: tuple[ParameterFitResult, ...]


class ReferenceProfile(DomainModel):
    spec: RecoverySpec
    simulation: SimulationSpec
    reference: tuple[ScalarParameter, ...]
    nominal_v: tuple[float, ...]
    nominal_jacobian_v: tuple[tuple[float, ...], ...]
    draws: tuple[ReferenceDraw, ...]
    environment: dict[str, str]
    source_sha256: str


def source_digest(paths: tuple[Path, ...]) -> str:
    root = Path(__file__).resolve().parents[1]
    return canonical_config_sha256(
        {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in paths}
    )


def make_reference(family: Family, spec: RecoverySpec) -> ReferenceProfile:
    sim = Simulator(protocol(family, 0.95), COORDINATES)
    nominal, j0 = sim.response(np.zeros(len(COORDINATES)))
    fit = spec.pilot.fit
    rows = []
    for row, q in enumerate(spec.parameters()):
        v, j = sim.response(q)
        resolution = screen(j, fit.sensitivity)
        fits = (
            ()
            if resolution.diagnostics
            else tuple(
                fit_parameters(sim.response, obs, sim.reference, fit)
                for _, obs in spec.observations(row, v)
            )
        )
        rows.append(
            ReferenceDraw(truth=q, voltage_v=v, jacobian_v=j, resolution=resolution, fits=fits)
        )
        print(family, spec.stage, row + 1, len(fits), "direct fits", flush=True)
    root = Path(__file__).resolve().parents[1]
    files = (
        *root.joinpath("battery/simulation").glob("*.py"),
        root / "battery/ml/pilot.py",
        root / "battery/ml/recovery.py",
        Path(__file__).resolve(),
    )
    return ReferenceProfile(
        spec=spec,
        simulation=sim.spec,
        reference=sim.reference,
        nominal_v=nominal,
        nominal_jacobian_v=j0,
        draws=tuple(rows),
        source_sha256=source_digest(files),
        environment={
            p: version(p) for p in ("pybamm", "pybammsolvers", "casadi", "numpy", "scipy")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("development", "confirmation"))
    args = parser.parse_args()
    output = args.output / args.stage
    output.mkdir(parents=True, exist_ok=False)
    for family in ("pulse", "wave"):
        profile = make_reference(family, RecoverySpec(stage=args.stage))
        (output / f"{family}.json").write_text(profile.model_dump_json())
