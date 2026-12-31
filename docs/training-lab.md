# Inspecting physics and data training

[Research index](research-index.md) · [Method coverage](research.md)

Build the searchable offline view from the repository root with
`python -m scripts.research_dashboard build/research.html`.
Open the file directly. The Training Lab link expects the hosted sibling
`index.html`. Paper links and repository records require network access.
The page embeds only the catalog, evidence filenames and two archived summary tables.


When does improving voltage hide a worse electrolyte prediction? Compare the objectives,
simulate a new drive and inspect the errors in physical units. These experiments extend
the [particle study](particle-study.md) inspired by [Brendel et al.](https://doi.org/10.1007/s13218-026-00943-x)
and the [nonlinear SPMe study](nonlinear-spme.md). Adaptive methods are extensions.
The calibrated physics default and the existing guarded prediction API remain unchanged.

## First experiment

Install the ML extra and use new directories for generation. This small CPU run
creates a self-contained HTML file with all traces embedded.

```sh
python -m pip install -e '.[ml]'
export PYBAMM_DISABLE_TELEMETRY=true
D=examples/generated
python -m benchmarks.spme_data "$D/spme-voltage"
python -m benchmarks.training_lab "$D/spme-voltage" "$D/first" --preset pilot --steps 200
open "$D/first/index.html"  # macOS, or open the file in a browser
python -m benchmarks.lab_predict "$D/first" --index 9 --request examples/lab-drive.json \
  --html "$D/first/drive.html" > "$D/first/drive.json"
```

1. Choose a run and a drive. Move the time slider to a change in current. Positive current charges the cell.
   Switch from voltage to salt to see the first control volume near the negative current collector.
   The salt RMSE covers all 60 volumes. Voltage error is in mV.
2. In **Model path**, follow the physical states into the network and back to the voltage equation.
   In **Training**, compare the norms and directions of the gradients at different steps.
   A negative cosine means the two descent directions oppose each other locally.
   Zero gradients have undefined direction. The reported matrix precedes any projection.
3. In **Compare runs**, compare validation voltage and salt errors. A point is on the
   Pareto frontier when no other run is at least as good on both axes and better on
   one. The frontier uses individual runs. Check the three-seed ranges separately.
   Test curves are available for analysis and never determine frontier membership.
4. Use a zero-based index from `schedule.json` to try a new drive. In the pilot,
   index 9 selects the Fourier model. The JSON result includes 121 voltages and a
   121 × 60 salt field in mol/m³. Open `drive.html` to scrub through time and all
   60 control volumes. The baseline and corrected fields use the same color scale.
   Toggle the correction to isolate what the network added. Both voltages use
   the same solid states and full voltage equation. Their difference in mV
   measures the impact of the network. This example has no reference labels.
   Input knots span 0–600 s at multiples of 5 s,
   with linear interpolation, nominal chemistry, SOC 0.40–0.70, 15–35 °C and ±4.5 A.
   Raw research predictions have no ensemble or calibrated uncertainty. Use the
   [guarded interface](nonlinear-spme.md) when fallback is required.

## What the network learns

The solver advances solid stoichiometry and a linear electrolyte approximation.
Six salt probes supply squared and cubed deviations with instantaneous, 6 s and
30 s memories. The 36 causal features drive a correction to 60 salt concentrations.
All eight operators start at equilibrium and subtract the pore-volume mean of the correction.
Those constraints are enforced by construction. Initial and inventory errors are
checked at evaluation. The network never receives reference voltage as an input.

| Architecture argument | Learned map |
| --- | --- |
| `linear` | Factorized linear map on nonlinear features |
| `reduced` | Learned amplitudes for fixed cosine modes |
| `coupled_ode` | A learned source reads the evolving electrolyte correction |
| `deeponet` | Tanh branch with learned spatial grid trunk |
| `nonlinear` | Second nonlinear branch layer with the same grid readout |
| `fno` | Spatial Fourier layer with 12 cosine modes on a reflected grid and a local path |
| `recurrent` | Bias-free gated recurrent unit with a salt readout |
| `neural_ode` | Driven latent differential equation integrated by midpoint steps. Physical features drive the latent state in one direction |

The separate particle operator retains its linear current branch and requires the
complete drive. The existing two-way coupled model stays separate. These experiments
cover one 600 s window. For longer drives, see [state carryover](transport-stream.md).

For SPMe, `--pde` weights the finite-volume salt residual on unlabeled drives.
The labeled losses `--salt`, `--voltage`, `--flux` and `--voltage-slope` compare
the field, voltage, conductance-normalized face transport and 5 s voltage changes.
Training differentiates a local linear voltage approximation. Scoring recomputes the
full nonlinear PyBaMM voltage expression. A data-only loss still uses solver features.
Use `--mode physics`, `--mode data` or `--mode hybrid` in a single trial.
The particle experiment supports diffusion, surface flux, supervised field and
optional spherical inventory balance via Simpson integration and integrated current.
The separate parameter pilot accepts `train(..., balance_method="pcgrad", history=rows)`
in `battery.ml.training` for voltage and parameter Jacobian losses.

| Method | Update |
| --- | --- |
| `fixed` | Keep configured weights throughout |
| `gradnorm` | [GradNorm](https://arxiv.org/abs/1711.02257) with exponent 1.5, frozen targets and a bounded multiplier step before renormalization |
| `annealing` | [Gradient annealing](https://arxiv.org/abs/2001.04536) anchors the first physics loss and smooths peak-to-mean derivative ratios with 0.1 new weight |
| `relobralo` | [ReLoBRaLo](https://arxiv.org/abs/2110.09813) with temperature 1, smoothing 0.9 and 1% random lookback |
| `curriculum` | Ramp observations from zero to their configured weights over the first half of training |
| `pcgrad` | [PCGrad](https://arxiv.org/abs/2001.06782) projects opposing weighted gradients in seeded order |

Each sampled step records raw loss, raw gradient norm and pairwise cosines, applied
weights, conflict count, combined gradient norm, learning rate and elapsed training time.
PCGrad's weighted scalar is descriptive. Its projected gradient drives Adam.
A zero weight disables an objective. Change `--record-every` to vary logging density.

## Reproduce the comparisons

```sh
python -m benchmarks.training_lab "$D/spme-voltage" "$D/replicated" \
  --preset replicated --steps 400 --labels 8 --virtual 128 --flux 0.1 --voltage-slope 0.1
python -m benchmarks.training_lab "$D/spme-voltage" "$D/scale" \
  --preset scale --steps 1500 --virtual 512 --record-every 50 --plan
python -m benchmarks.training_lab "$D/spme-voltage" "$D/scale" --resume --colab
python -m benchmarks.training_lab "$D/spme-voltage" "$D/scale" --inspect
```

The pilot pairs two controls, six hybrid methods on DeepONet and four other
architectures at fixed weights. Replicated repeats it at seeds 113, 127 and 139.
Scale crosses two label budgets, widths and methods at three seeds. Use
`--preset single --architecture recurrent --method annealing` for one experiment
or `--preset cross` for all 48 hybrid combinations. See [the matched study](matched-spme.md) for an interactive three-seed comparison. From Python, supply a list of
`battery.ml.hybrid_study.Trial` objects to `benchmarks.training_lab.prepare`,
then `launch` and `benchmarks.lab_report.evaluate`.

Planning freezes a finite queue. Resume uses its stored settings. Omit `--colab`
for local CPU execution. The [Colab worker](../benchmarks/lab_fit.py) needs the
authenticated Colab CLI, uses one named T4 and requests shutdown even on failure.
It receives training arrays and code. Split hashes identify the withheld archives.
Evaluation checks archive hashes and trainer sources locally. Keep the matching code revision.
The worker has a 720 s execution timeout. A failed queue can be relaunched if no
weights were written. It does not resume an interrupted optimizer.

Optional `--measured "$D/calibration-data"` during inspection adds a local
[LG M50](../benchmarks/m50_data.py) cell 03 discharge, 2.5 A over 0.5–4 Ah.
It compares measured voltage with nominal physics and a cell 02 calibration.
No measured labels enter these neural fits. The HTML includes the displayed
measurements, so keep it local when using private inputs.

```sh
python -m benchmarks.particle_data "$D/particle-study" --labels 100 --virtual 10000
python -m benchmarks.particle_adaptive "$D/particle-study" --output "$D/methods" \
  --steps 500 --inventory-weight 0.1 --record-every 10
python -m benchmarks.particle_adaptive "$D/particle-study" --output "$D/weights" \
  --steps 500 --methods fixed --data-weights 0.01 0.1 1 10 100 1000 10000
python -m benchmarks.particle_report "$D/methods" --data "$D/particle-study"
python -m benchmarks.particle_report "$D/weights" --data "$D/particle-study"
python -m benchmarks.particle_data "$D/particle-1k" --labels 1000 --virtual 10000
for seed in 41 42 43
do
  python -m benchmarks.particle_capacity "$D/particle-1k" "$D/capacity-$seed" --seed "$seed"
done
python -m benchmarks.particle_report "$D/capacity-41" --data "$D/particle-1k" \
  --replicates "$D/capacity-42" "$D/capacity-43"
```

The recorded 100-label archive included optional cell 03 drives via `--measured`.
Those drives do not enter the particle scores here. The report reloads each numeric
artifact, checks its hash and verifies the held-out surface errors before rendering.

### Larger particle queue

```sh
python -m benchmarks.particle_data "$D/particle-10k" --labels 10000 --virtual 10000
python -m benchmarks.particle_queue "$D/particle-10k" "$D/large" --plan
python -m benchmarks.particle_queue "$D/particle-10k" "$D/large" --job 0
```

Job 0 probes 20 steps at width 200 and 5,000 collocation points. Jobs 1–4
use smooth drives for 100,000 steps each and 5–8 use rough drives for 500,000
each. Each group runs annealing, fixed, data-only and physics-only in that order.
Run one index at a time, optionally with `--device cuda` on a CUDA machine.
The file is a local queue with no timer or paid allocation. Check the cost on the
target machine before launching a long fit. Each job writes its own output directory.
The design retains our linear particle branch, a single seed and temporal Fourier
scale 10. The long jobs are a planned comparison, not a replication claim.

#### Stop and resume a single job

For bounded local work, use a fresh queue. These two invocations split the same
20-update probe at step six. Replace the job index with a longer scheduled arm
only after checking throughput on the target machine.

```sh
python -m benchmarks.particle_queue "$D/particle-10k" "$D/bounded" --plan
python -m benchmarks.particle_queue "$D/particle-10k" "$D/bounded" --job 0 --max-steps 6 --checkpoint-every 4
python -m benchmarks.particle_queue "$D/particle-10k" "$D/bounded" --job 0 --resume --max-steps 14
```

`--max-steps` bounds **new** Adam updates. Each invocation prints cumulative
completed steps, remaining steps, training seconds, projected remaining seconds
and a SHA-256 of the checkpoint file. Supply `--units-per-hour` with an observed
rate to estimate cumulative and remaining compute units at that rate. These
estimates extrapolate the recorded training loop only. They exclude startup,
I/O, lost updates, scoring and idle runtime. Check billed usage separately.
The command runs on its current machine and never requests a remote accelerator.

A checkpoint is replaced atomically every 500 updates by default and at the end
of each chunk. A crash loses work since the last save. If no save exists, restart
without `--resume`. Otherwise use `--resume` with the same code, job, archive,
hardware and software environment. Keep one writer per queue on a local filesystem.
The CLI enables deterministic algorithms for bounded jobs. CPU and CUDA runs use
different random streams and must start separately. Exact parity was tested on CPU.
CUDA behavior across machines or driver revisions remains unverified.

The training loop restores the model, Adam moments and step counters, adaptive
loss state, Python generator for projection and random lookback, both active
PyTorch draw streams and the original diagnostic history. It computes learning
rates and curriculum phase from the global update count and full job length.
The 500,000-step jobs sample 101 diagnostic rows. The final checkpoint can retry
scoring without training again. Only after local holdout replay succeeds does the
worker publish the job directory containing weights, report and inspector.

Use trusted local checkpoints. Each file contains a 32-byte SHA-256 digest
followed by numeric NPZ arrays and a JSON manifest. The loader checks the digest,
size, training inputs, source hashes, runtime and tensor shapes and disables
pickle loading. The digest detects corruption. Anyone who can rewrite a checkpoint
can also replace its digest. Keep an independent copy of the printed file hash
if moving a checkpoint between trusted machines.

[Regression tests](../tests/test_modeling_particle_resume.py) cover every loss
policy, single-source controls, interruption during save and replay, and corrupt
or mismatched checkpoints. In a local CPU run with the 10,000-profile archive,
the split probe above and the original one-shot probe produced identical operator
files, scores and diagnostic values excluding timing. This checks reproducibility
of the short probe only.

#### Run a bounded chunk on Colab

The [Colab CLI adapter](../benchmarks/particle_colab.py) uses the same nine jobs
and the signed-in `colab` command. Start with a **fresh** queue. Check the exact
bundle locally before considering a paid run.

```sh
python -m benchmarks.particle_queue "$D/particle-10k" "$D/t4" --plan
python -m benchmarks.particle_colab "$D/particle-10k" "$D/t4" --job 0 --max-steps 10
```

Without `--execute` this verifies the schedule, arrays, hashes and any supplied
checkpoint, prints the transfer size and update budget, and exits locally.
Adding **`--execute`** requests one named T4 and can consume compute units.
For example, to split the short probe across two sessions, check `colab usage`
and the transfer budget before each invocation.

```sh
python -m benchmarks.particle_colab "$D/particle-10k" "$D/t4" --job 0 \
  --max-steps 10 --sync-every 5 --max-seconds 900 --execute
python -m benchmarks.particle_colab "$D/particle-10k" "$D/t4" --job 0 \
  --max-steps 10 --sync-every 5 --max-seconds 900 --resume --execute
```

* Each invocation permits at most 100,000 new updates and 3,600 seconds of
  session commands. The clock starts before allocation and includes uploads.
  Each sync covers at most 1,000 updates, with a default of 500. Training and
  transfer errors stop the invocation. The adapter attempts to stop its own
  named session in a separate 90-second cleanup window. After an interrupted
  client or failed stop, check `colab sessions` and use the printed
  `colab stop -s SESSION` command if needed. Timeouts cannot guarantee release
  or set a billing cap. Check actual usage separately.
* The VM receives selected trainer sources and one scale's active synthetic
  training arrays. The 10,000-label hybrid bundle is about 553 MB, sent in 132
  parts once per session. Data-only uses about 529 MB and physics-only 24 MB.
  Repeated short sessions incur repeated upload costs. Neither measured traces
  nor the holdout archive are uploaded.
* After each sync the host checks the checkpoint digest, job, sources, runtime,
  optimizer step, shapes, finite values and history continuity before replacing
  its local copy. If there is a checkpoint, add `--resume` to continue from
  that update. Otherwise restart the chunk without it. Training needs the same
  code, dataset and matching deterministic T4 runtime. CPU checkpoints and other
  revisions cannot be mixed with this run. Final holdout replay and reporting
  run locally after release. A completed checkpoint can retry failed scoring
  without allocating a VM.
* [Tests](../tests/test_modeling_particle_colab.py) use CPU calculations with
  a simulated CLI. Transfer staging was exercised on the real synthetic archive.
  Live accelerator behavior and billing require a separately authorized run.

## Observed results and decisions

The [evidence record](evidence/training-lab.json) contains settings, split and
source hashes, seed ranges and particle scores for 115 fits. These are exploratory
comparisons on reused synthetic profiles. No holdout provides measured internal states.

| SPMe test result, median of three seeds | Voltage RMSE (mV) | Salt RMSE (mol/m³) |
| --- | ---: | ---: |
| Physics, 400 steps | 0.2695 | 5.336 |
| Data, 8 labels | 0.2035 | 6.453 |
| Fixed hybrid | 0.2152 | 4.700 |
| Annealing | 0.1373 | 5.835 |
| PCGrad | 0.2072 | 4.756 |
| Fourier, fixed | 0.1964 | 4.328 |
| Recurrent, fixed | 0.2010 | 4.053 |

The 36 CPU runs used width 48. Check validation on 24 profiles separately from
the 32 test drives (12 pulse, 12 chirp, 8 constant). Annealing reduced median
voltage error by 36% relative to fixed hybrid while increasing salt error by 24%.
Parameter counts differ across architectures. The 24 T4 runs used 1,500 steps
and omitted flux and slope losses. At width 96 with 64 labels, fixed scored
0.1025 mV and 2.388 mol/m³, GradNorm 0.0982 mV and 2.410 mol/m³. Avoid comparing
GPU memory across these fits because the prior model could still reside in memory.

At 10 particle labels with inventory enabled, diffusion and boundary gradients
opposed one another at 45 of 50 defined samples for fixed and 34 of 50 for
annealing. This observation does not establish causality. In the separate
capacity comparison, all three seeds favored annealing over both controls and fixed
hybrid at both widths and budgets. The table shows median application surface NMAPE
in percent across seeds 41, 42 and 43. Physics uses zero labels. The same physics
control is reused at both label budgets for each width.

| Width | Labels | Physics | Data | Fixed hybrid | Annealing [range] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 | 100 | 13.05 | 3.24 | 5.97 | 2.11 [1.79–2.13] |
| 48 | 1,000 | 13.05 | 2.97 | 3.58 | 1.45 [1.14–1.53] |
| 96 | 100 | 14.75 | 3.24 | 4.32 | 1.54 [1.25–1.73] |
| 96 | 1,000 | 14.75 | 2.87 | 2.78 | 1.18 [1.14–1.44] |

Open `replicated.html` in the first capacity directory for the combined report.
The separate six-method and seven-weight particle sweeps still use seed 41 only.
Repeat with fresh application drives before selecting a model.

**Decided.** Keep raw invalid trajectories out of model selection. Review exposed a
+4 A charge at 70% SOC and 35 °C that exceeded the Chen2020 voltage window despite
valid input bounds. The evaluator now rejects output outside 2.5–4.2 V. See
[regression cases](../tests/test_modeling_training_lab.py). No model is promoted.
The maintainer should require fresh measured validation, uncertainty calibration
and separate parameter-recovery tests before considering a change of default.

### Inspect and sequence the long fits

For automatic recovery across temporary T4 sessions, use the separate
[bounded campaign runner](particle-recovery.md). The scheduler below retains
its original stop-on-interruption policy.

Run the following commands in a checkout with the ML extra. Replace the two
paths with your verified 10,000-profile data and the queue created by
`benchmarks.particle_queue --plan`. Keep the queue on a trusted local filesystem.

```sh
DATA=examples/generated/particle-10k-01
QUEUE=examples/generated/particle-colab-1224
python -m benchmarks.particle_schedule "$DATA" "$QUEUE"
```

Without execution flags this is a read-only status check. It does not call
Colab, block a running trainer or allocate compute. It validates the queue
against the design manifest, reads the last completed local checkpoint for
each job and checks published weights against that checkpoint. This status
does not rehash the large input arrays or independently replay test scores.
The worker verifies the full inputs before launch and replays scores before
publishing. The displayed training seconds exclude uploads, cold starts,
syncs and scoring. Account units must be checked separately with `colab usage`.

| Priority | Input length scale | Updates per fit | Physics only | Data only | Fixed hybrid | Annealed hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 1.0 | 100,000 | 4 | 3 | 2 | 1 |
| Rough | 0.1 | 500,000 | 8 | 7 | 6 | 5 |

The eight long jobs total 2.4 million optimizer updates. Job 0 is the
separate transfer probe. The default order runs both single-source controls
before their hybrid comparisons. Supply a subset to avoid starting another
arm. This example authorizes **one paid T4 session** with at most 20,000
new updates on job 4 and a 1,200 second command deadline.

```sh
python -m benchmarks.particle_schedule "$DATA" "$QUEUE" --order 4 \
  --execute --sessions 1 --steps 20000 --session-seconds 1200
```

The session count and new updates are shared across the entire invocation.
The per-session limit includes allocation and transfers. Local preparation,
the separate stop attempt and scoring are outside this limit. These limits
are independent of the account's billing rate. A session may finish fewer
steps. Each confirmed 1,000-step chunk is stored locally. A final short
chunk is allowed. A timeout, lost connection, stale checkpoint, failed score
or failed shutdown stops dispatch. Check `colab sessions` before resuming.
Only a new explicit invocation can allocate more sessions after a failure.

The status `queued` means there is no checkpoint. `resume` means optimizer
state exists. `score` means training is finished and local evaluation is
pending. A scoring retry cannot start a T4. `scored` means the published
operator and trial match the final checkpoint. No background timer, cloud
credential or recurring job is installed.
