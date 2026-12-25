"""Run the paired measured-drive CPU study. Existing pinned TU Berlin ranges only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pybamm
import torch

from battery.ml import drive_scale as study
from battery.ml.drive_cycles import fit_drives
from benchmarks.drive_cycles import DOI, PARTS, PROFILES, read, verified_range


def run(cache: Path, recipe: study.Recipe) -> dict:
    if torch.get_num_threads() != 1:
        raise ValueError("use one Torch CPU thread for paired timing")
    begin = perf_counter()
    with TemporaryFile() as file:
        for part in PARTS:
            file.seek(part[1])
            file.write(verified_range(cache, part, False))
        with ZipFile(file) as archive:
            train = tuple(read(archive, "NMC063", name)[0] for name in PROFILES["NMC063"])
            ridge = fit_drives(train)
            training = study.prepare(train)
            trials = []
            models = []
            for arch in recipe.architectures:
                for seed in recipe.seeds:
                    start = perf_counter()
                    fitted = study.fit(training, arch, seed, recipe)
                    seconds = perf_counter() - start
                    trials.append(dict(**fitted.record(), train_seconds=seconds))
                    models.append(fitted)
                    print(arch.name, seed, round(seconds, 2), flush=True)
            # Only now open measured evaluation members. All weights and scaling are frozen.
            rows = []
            example = {}
            for cell in ("NMC068", "NMC069"):
                for name in PROFILES[cell]:
                    sample, idle = read(archive, cell, name)
                    p = study.simulate(sample.drive)
                    controls = study.controls(p, ridge)
                    estimates = {arch.name: {} for arch in recipe.architectures}
                    for model in models:
                        estimates[model.architecture.name][str(model.seed)] = model.predict(
                            p, diagnostic=True
                        )
                    target = sample.observed.voltage_v
                    peak = -min(sample.drive.program.current_a)
                    rows.append(
                        dict(
                            cell=cell,
                            profile=name,
                            source_sha256=sample.drive.source_sha256,
                            idle_s=idle,
                            peak_a=peak,
                            above_training_peak=peak > ridge.peak_a,
                            controls={k: study.score(v, target) for k, v in controls.items()},
                            scores={
                                k: {seed: study.score(v, target) for seed, v in series.items()}
                                for k, series in estimates.items()
                            },
                        )
                    )
                    if not example:
                        # First profile in published order, first paired seed. No ranking.
                        step = slice(None, None, 6)
                        example = dict(
                            cell=cell,
                            profile=name,
                            seed=recipe.seeds[0],
                            stride=6,
                            time_s=sample.drive.program.time_s[step],
                            current_a=sample.drive.program.current_a[step],
                            measured_v=target[step],
                            spme_v=p.voltage_v[step].tolist(),
                            positive_electrolyte_mol_m3=p.concentrations[step, -1].tolist(),
                            predicted_v={
                                k: v[str(recipe.seeds[0])][step].tolist()
                                for k, v in estimates.items()
                            },
                        )
    return dict(
        schema="drive-scale.v1",
        recipe=recipe.model_dump(),
        seeds_paired=True,
        source=dict(
            author="Jiaqi Yao",
            title="Lithium-Ion Battery Drive Cycle Dataset",
            publisher="Technische Universität Berlin",
            year=2024,
            doi=DOI,
            license="CC BY 4.0",
            ranges=PARTS,
            modifications="Selected 300 s starts at 25 C. First evaluation trace shown at every sixth knot.",
        ),
        physics=dict(
            model="Chen2020 SPMe",
            initial_soc=study.FULL,
            initial_step_s=study.INITIAL_STEP_S,
            ambient_c=25,
            concentrations=study.FIELDS,
            current_time_constants_s=study.DEFAULT_SPEC.time_constants_s,
            tdnn_lags_s=study.LAGS_S,
        ),
        environment=dict(
            torch=torch.__version__,
            pybamm=pybamm.__version__,
            numpy=np.__version__,
            device="cpu",
            threads=1,
        ),
        code_sha256={
            name: sha256(Path(path).read_bytes()).hexdigest()
            for name, path in (("scientific", study.__file__), ("runner", __file__))
        },
        training=dict(
            ridge=ridge.model_dump(),
            samples_per_profile=training.residual_mv.shape[1],
            trial_count=len(trials),
            trials=trials,
            train_seconds=sum(t["train_seconds"] for t in trials),
        ),
        held_out=rows,
        previously_inspected=True,
        summary=study.summarize(rows, recipe),
        example=example,
        elapsed_seconds=perf_counter() - begin,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--recipe", type=Path, help="JSON Recipe override")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("choose a new output file")
    torch.set_num_threads(1)
    config = (
        study.Recipe.model_validate_json(args.recipe.read_bytes())
        if args.recipe
        else study.Recipe()
    )
    result = run(args.cache, config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
