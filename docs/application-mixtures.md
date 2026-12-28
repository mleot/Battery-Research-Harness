# Training particle models on mixed application currents

[Illustrated review](evidence/application-mixtures/README.md) ·
[Scores](evidence/application-mixtures/report.md) ·
[Run record](evidence/application-mixtures/report.json)

[Brendel et al.](https://doi.org/10.1007/s13218-026-00943-x) found that
current smoothness affected transfer to application profiles. This extension
of the [particle study](particle-study.md) holds capacity, label count,
optimizer schedule, collocation points, Fourier scale and paired seeds
constant across training distributions.

## Preview the work

Previously a high-capacity fit with no step count silently requested 4,500,000
updates. It now prints the plan and exits with code 2. Preview either preset
without data files, output writes or training. These commands need the ML extra.

```sh
python -m benchmarks.application_mixtures fit DATA OUT --dry-run
python -m benchmarks.application_mixtures fit DATA OUT --high-capacity --dry-run
python -m benchmarks.application_mixtures fit DATA OUT --high-capacity --steps-per-fit 20 --dry-run
```

Expect 10,800, 4,500,000 and 180 updates respectively. Remove `--dry-run`
to train on prepared archives. The plan goes to stderr during execution.
Use `--steps-per-fit 500000` or Python `run(data, out, high_capacity=True, steps=500000)`
to explicitly restore the former full run. Call
`benchmarks.application_mixtures.plan(high_capacity=True, steps=20).total_updates`
to inspect the count in Python. Counts exclude preparation and scoring.

The old `--steps` spelling still means updates **per fit** here. In
`benchmarks.particle_campaign` and `benchmarks.particle_schedule` it means
`--total-steps` across all jobs and sessions. Those commands remain read-only
without `--execute`. Supply each budget only once.

## Reproduce the CPU pilot

With the ML extra installed, use two unused directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
python -m benchmarks.application_mixtures prepare build/mix-data
python -m benchmarks.application_mixtures fit build/mix-data build/mix-run
```

The first command generates fresh PyBaMM 26.12.1.0 labels and test surfaces.
The second verifies the split hashes, regenerates the input design, trains
nine networks and writes their numerical weights and a JSON report.
The particle worker, queues and serving weights are unchanged.

The smooth and rough groups use Gaussian length scales 1 and 0.1. The
mixed group interleaves a smooth draw, a delayed isolated pulse, a
five-level staircase and a reversal. Switching times, levels and signs
are randomized. Each structured drive uses a base magnitude sampled from
0.5 to 2.5 A. The Gaussian inputs retain their natural amplitudes.
Both the labeled and virtual pools change together. Scores therefore
measure distribution choice, including amplitude differences.

Compare all fits directly, without selecting on test data. The standard
16 application traces are reused from the earlier benchmark. The independent
switching, smooth and rough tests use seeds 7205, 7206 and 7207. They have
24, 16 and 16 profiles respectively. The application shapes are related
to the mixed training families. Only the switching test challenges the
models with repeated irregular switching between rest and both polarities.

## Optional larger experiment

```sh
python -m benchmarks.application_mixtures prepare build/mix-large-data --high-capacity
python -m benchmarks.application_mixtures fit build/mix-large-data build/mix-large --high-capacity --steps-per-fit 1200
```

The [larger CPU comparison](evidence/application-large-1225/README.md)
used this preset with `--steps 1200`. The full schedule remains unrun. Each fit uses 1,000 labeled and
10,000 virtual profiles, width 200, temporal scale 100, 5,000 collocation
pairs, 500,000 updates and field weight 1,000. All nine fits use the same
settings. To probe cost, pass `--steps 20` to the fit command. Use
`--method annealing` or another existing balancing policy and
`--data-weight 1` to vary weighting. Defaults use fixed weights and CPU.
`--device cuda` uses an existing local device. Runs do not provision cloud
resources or resume from historical checkpoints.

These settings borrow from Tables 1 and 2 of the paper. The repository’s
linear branch, shallow trunks, initial learning rate of 0.001 and matched
settings across smoothness levels differ from the main paper protocol.
The larger option tests the same distribution question at higher capacity.
