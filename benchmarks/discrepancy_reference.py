"""Generate reusable synthetic observations and expensive matched-model controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from battery.domain.base import DomainModel
from battery.domain.parameter import ScalarParameter
from battery.ml.datasets import Family
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.simulation.inference import ParameterFitResult, fit_parameters
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import SensitivityResult, screen
from battery.simulation.solver import Simulator
from benchmarks.recovery_reference import source_digest


class Control(DomainModel):
    row: int
    truth: tuple[float, ...]
    dfn_v: tuple[float, ...]
    dfn_j: tuple[tuple[float, ...], ...]
    spme_v: tuple[float, ...]
    spme_j: tuple[tuple[float, ...], ...]
    screens: tuple[SensitivityResult, SensitivityResult]
    dfn_fits: tuple[ParameterFitResult, ParameterFitResult]
    spme_fits: tuple[ParameterFitResult, ParameterFitResult]


class Reference(DomainModel):
    spec: DiscrepancySpec
    source_sha256: str
    versions: dict[str, str]
    reference: tuple[ScalarParameter, ...]
    profiles: dict[Family, tuple[Control, ...]]
    elapsed_s: float


def provenance() -> tuple[str, dict[str, str]]:
    root = Path(__file__).resolve().parents[1]
    files = (
        *sorted((root / "battery/simulation").glob("*.py")),
        root / "battery/ml/discrepancy_design.py",
        root / "battery/ml/pilot.py",
        Path(__file__).resolve(),
    )
    return source_digest(files), {p: version(p) for p in ("pybamm", "numpy", "scipy")}


def _chunk(
    args: tuple[DiscrepancySpec, Family, tuple[int, ...]],
) -> tuple[tuple[ScalarParameter, ...], list[Control]]:
    spec, family, indices = args
    dfn = Simulator(spec.recipe(family, "DFN"), COORDINATES)
    spme = Simulator(spec.recipe(family, "SPMe"), COORDINATES)
    if dfn.reference != spme.reference:
        raise ValueError("model parameter references differ")
    draws = spec.parameters(calibration=False)
    controls = []
    for row in indices:
        q = draws[row]
        v, j = dfn.response(q)
        sv, sj = spme.response(q)
        targets = spec.observations(family, row, v)
        controls.append(
            Control(
                row=row,
                truth=q,
                dfn_v=v,
                dfn_j=j,
                spme_v=sv,
                spme_j=sj,
                screens=(screen(j, spec.fit.sensitivity), screen(sj, spec.fit.sensitivity)),
                dfn_fits=tuple(
                    fit_parameters(dfn.response, t, dfn.reference, spec.fit) for t in targets
                ),
                spme_fits=tuple(
                    fit_parameters(spme.response, t, spme.reference, spec.fit) for t in targets
                ),
            )
        )
        print(family, row + 1, "of", spec.draws, "controls ready", flush=True)
    return dfn.reference, controls


def generate(spec: DiscrepancySpec, workers: int) -> Reference:
    start = perf_counter()
    digest, versions = provenance()
    families: tuple[Family, ...] = ("pulse", "wave")
    groups = min(max(1, workers // 2), spec.draws)
    jobs = [
        (spec, family, tuple(range(i, spec.draws, groups)))
        for family in families
        for i in range(groups)
    ]
    profiles = {family: [] for family in families}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(_chunk, jobs))
    for (_, family, _), (reference, rows) in zip(jobs, batches, strict=True):
        if reference != batches[0][0]:
            raise ValueError("reference drift between batches")
        profiles[family].extend(rows)
    if provenance() != (digest, versions):
        raise ValueError("source changed while generating controls")
    return Reference(
        spec=spec,
        source_sha256=digest,
        versions=versions,
        reference=batches[0][0],
        profiles={f: sorted(rows, key=lambda r: r.row) for f, rows in profiles.items()},
        elapsed_s=perf_counter() - start,
    )


def read_reference(path: Path) -> Reference:
    data = path.read_bytes()
    if sha256(data).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("control digest mismatch")
    ref = Reference.model_validate_json(data)
    if provenance() != (ref.source_sha256, ref.versions):
        raise ValueError("control environment or source changed")
    if set(ref.profiles) != {"pulse", "wave"}:
        raise ValueError("expected both profiles")
    for controls in ref.profiles.values():
        if [c.row for c in controls] != list(range(ref.spec.draws)) or not np.array_equal(
            [c.truth for c in controls], ref.spec.parameters(calibration=False)
        ):
            raise ValueError("control split mismatch")
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    args.directory.mkdir(parents=True)
    path = args.directory / "controls.json"
    ref = generate(DiscrepancySpec(), args.workers)
    path.write_text(ref.model_dump_json() + "\n")
    path.with_suffix(".sha256").write_text(sha256(path.read_bytes()).hexdigest() + "\n")
    read_reference(path)
    print("Validated", path)
