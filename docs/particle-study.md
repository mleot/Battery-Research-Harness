# Learning anode diffusion from labels and PDEs

**Intent.** Test when physics can replace simulated labels in a 600 s single-particle operator.
[Brendel et al.](https://doi.org/10.1007/s13218-026-00943-x) supply the design.
This reduced pilot makes no claim about measured concentration or whole-cell voltage.

**Decision rule before scoring.** Pair three initializations across loss arms at each length scale.
For each label budget pick the hybrid weight with lowest median seed error on the
16 independent Gaussian profiles (ID validation), breaking ties toward smaller weights.
Score all arms on the same 16 application profiles, with no further tuning. Each seed's
score is the mean of profile surface NMAPE percentages (Eq. 14). A hybrid win requires
lower median error than both controls at the same scale and budget, with all fits finite.
Report the range across seeds, errors by application and an independent check using cell 03
currents. Keep the calibrated SPMe default unchanged regardless of the comparison.

**Follow-up after the primary comparison.** The rough-current physics-only median
was 50.38%. Test one sensitivity at fixed rough inputs, seeds, width 48, label
budgets, collocation and 5,000 updates. Change only the temporal Fourier standard
deviation from 100 to 10. The directional check is whether this lowers the
physics-only error on Gaussian validation and application profiles. Report all arms.
This reuses the evaluation profiles, so it is exploratory and cannot replace the primary run.

**Separate challenge.** Before checking the follow-up results, freeze 24 new
independent switching profiles (seed 9041, 5–90 s dwell, ±1 or ±2.5 A or rest).
Compare the exported full-budget triplets from both runs. Report raw ensemble
surface errors and the number and errors of trajectories passing both default
guards. The recovered SPM profiles are excluded from accepted-error statistics.

## Primary results

All 60 fits finished on a Colab T4. Median surface NMAPE in percent for the 16
application profiles is followed by the minimum and maximum over three seeds.
Lower is better. These scores evaluate raw networks with fallback disabled.
The physics-only control uses zero labels and is reused across budgets.

| Current length | Labels | Data | Physics | Hybrid | Selected data weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 23.35 (23.28–23.43) | 5.25 (4.39–5.91) | **5.02 (4.76–5.75)** | 1 |
| 1 | 10 | 4.88 (4.62–6.96) | 5.25 (4.39–5.91) | **4.22 (3.49–4.36)** | 1 |
| 1 | 100 | 4.13 (3.98–5.10) | 5.25 (4.39–5.91) | **3.83 (3.77–4.00)** | 1 |
| 0.1 | 1 | **21.31 (21.29–21.51)** | 50.38 (49.88–50.67) | 32.23 (31.35–32.61) | 100 |
| 0.1 | 10 | **13.93 (13.81–14.02)** | 50.38 (49.88–50.67) | 25.96 (21.71–27.04) | 100 |
| 0.1 | 100 | **2.00 (1.94–2.60)** | 50.38 (49.88–50.67) | 4.33 (3.31–5.43) | 100 |

With smooth training currents, the hybrid with 10 labels nearly matched the
data-only model with 100. For rough training currents, the residual terms hurt
at every budget in this configuration. Seed ranges overlap for several comparisons.
The sample is too small to establish an ordering across datasets. The primary
design also varies width, number of updates, point count and Fourier scale with
current smoothness. It cannot isolate a causal effect of smoothness.

[Raw scores and settings](evidence/particle-study.json) include every arm and seed,
training error on the first min(16, label count) profiles, validation, constant current,
pulse, staircase, current reversal and a separate measured-input check.
For [Chen et al. LG M50 cell 03](measured-calibration.md#reproduce), we used the
first 600 one-second current samples of steps 7, 12, 17 and 22 after prepending
a zero. The 0.5–7.5 A discharges include extrapolation beyond the interactive limit.
With 100 labels and length 0.1, median error was 1.04% for data, 47.42% for physics
and 1.73% for hybrid. All targets use a simulated 50% initial SOC, independent of
the original cell state. No observed voltage enters this experiment.

## Temporal features and fresh switching profiles

The [30-fit follow-up](evidence/particle-control.json) reduced the rough-current
physics-only median from 45.15% to 4.37% on Gaussian validation and from 50.38%
to 3.84% on application profiles. Lower-frequency features helped at this training
budget. This sensitivity makes a general conclusion against PDE supervision premature.

| Labels | Data | Physics | ID-selected hybrid (weight 1) |
| ---: | ---: | ---: | ---: |
| 1 | 21.29% | **3.84%** | 5.03% |
| 10 | 14.16% | **3.84%** | 4.65% |
| 100 | **1.51%** | 3.84% | 1.61% |

The 100-label hybrid with weight 100 achieved 0.94% on the same application set.
Its validation error was higher, so using that number as the selected result would
let the test set determine the winner.

For the [24 new switching profiles](evidence/particle-switching.json), each value
below uses the three-member ensemble mean. The original six ensembles fell back
on all 24 inputs. The follow-up produced these results with the same default guards.

| Follow-up mode | Mean over all raw predictions | Accepted | Mean on accepted | Worst accepted |
| --- | ---: | ---: | ---: | ---: |
| Physics | 4.84% | 4/24 | 2.88% | 3.97% |
| Data | 4.82% | 15/24 | 4.49% | 5.97% |
| Hybrid | **3.32%** | 11/24 | 2.76% | 3.65% |

The accepted subsets differ. Use the all-profile column for a paired comparison.
The guards catch substantial disagreement and inventory errors but can miss local
surface errors. Calibrating their thresholds requires a separate validation set.
These are synthetic SPM tests. Transfer to nonlinear SPMe kinetics remains open.

## Implementation and scope

* The [reference](../battery/ml/particle.py) solves the isothermal Chen2020 PyBaMM
  SPM at 1 Hz with ten Galerkin particle nodes and evaluates the even polynomial at
  21 radii. Inputs use positive charging. The solver adapter converts polarity once.
* In units of radius R, duration T = 600 s and concentration increment C = 1000 mol/m³,
  the residuals are `u_t − α (u_rr + 2 u_r / r)` and `u_r(1,t) − β I(t)`.
  Here α = TD/R² and β = R/(C A L F D a), where a = 3ε/R. This gives a positive
  gradient under charge. The volume average must change by 3αβ times the integral
  of current over dimensionless time. The center is excluded from collocation.
* The [operator](../battery/ml/particle_training.py) uses a linear bias-free branch
  (the paper's linear variant), separate radial and temporal tanh networks, cosine
  radial features and sine/cosine temporal features. Multiplication by normalized
  time enforces the initial condition. Zero current preserves the initial field.
  Nested forward-mode automatic differentiation computes radial curvature.
  The entire current history is known in advance. This is unsuitable for streaming
  forecasts where future current is unknown.
* We subtract each periodic Gaussian sample's starting value. Separate seeds
  generate 10,000 unlabeled profiles, 100 nested labels and 16 validation profiles
  per scale. Each step shares four virtual profiles and paired label draws across
  independent parameter blocks. Loss is 0.1 times diffusion MSE plus boundary MSE
  for physics, unit field MSE for data and the sum of the physical terms and
  weighted field MSE for hybrid. Label batches use all profiles through ten,
  then 10% with replacement. Optimizer steps are matched within a scale.
* This is a budgeted adaptation. The main paper uses deeper networks, up to 10,000
  labels and 100,000 or 500,000 steps. Here the smooth and rough arms use widths
  32 and 48, 256 and 512 Hammersley pairs and 2,500 and 5,000 Adam updates.
  The initial learning rate is 0.001, decayed by 0.8 every tenth of training.
  Only two hybrid weights were tested. [Regression cases](../tests/test_modeling_particle.py)
  cover derivatives, loss isolation, mass balance, input signs and numeric export.

## Try it

With the simulation extra installed, run the example locally.

```sh
python -m battery.tools.predict --particle-example | python -m battery.tools.predict --particle -
```

```python
from battery.tools.particle import ParticleRequest, predict_particle

request = ParticleRequest(
    mode="hybrid", length_scale=0.1, temporal_std=10, include_field=True,
    time_s=(0, 1, 150, 299, 300, 450, 600),
    current_a=(0, -0.5, -0.5, -0.5, 0, 0, 0),
)
result = predict_particle(request)
if result.prediction:
    print(result.prediction.used, result.prediction.surface_mol_m3)
print(result.diagnostics)
```

The same request works via HTTP `POST /v1/particles` and MCP `predict_particle`
with `--modeling`. Provide integer seconds from 0 to 600 and currents starting at
zero within ±2.5 A. Values are interpolated linearly at 1 Hz. Results are returned
at the requested times. Each optional field row is a concentration series in mol/m³.

**Decided.** Direct `spm` remains the default. Opt into `physics`, `data` or `hybrid`
to use a three-member ensemble. Leave out `temporal_std` for the primary settings
(10 with length 1, 100 with length 0.1). Set `length_scale=0.1, temporal_std=10`
for the follow-up. The supervised modes
use 100 labels. For a learned request the candidate is checked at all 601 times.
If installed coefficients fail verification, surface standard deviation exceeds
`max_spread_mol_m3` or charge imbalance exceeds `max_inventory_error_mol_m3`,
the whole response falls back to PyBaMM with status `partial`. Both default limits
are exploratory 50 mol/m³ thresholds. They do not bound prediction error.
The model uses no observed internal state and leaves `predict_cell` unchanged.

## Reproduce

Install `.[ml]` and use a fresh output directory. The optional measured check
requires the verified cell 03 CSV from the [calibration benchmark](measured-calibration.md#reproduce).
Leave off `--measured` to run the synthetic comparison alone. For local CPU training
omit `--colab` on both training commands. Each remote run needs the authenticated
Colab CLI, requests a temporary T4 and stops it in a finally block.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
run=examples/generated/particle-repeat
python -m benchmarks.particle_data "$run" --measured examples/generated/calibration-data
python -m benchmarks.particle_train "$run" --colab
python -m benchmarks.particle_score "$run"
python -m benchmarks.particle_train "$run" --colab --time-control
python -m benchmarks.particle_score "$run" --time-control
python -m benchmarks.particle_challenge "$run" --prepare
python -m benchmarks.particle_challenge "$run"
```

The local design hashes the training and holdout archives. Only synthetic training
arrays, the fit script and the standalone training module go to Colab. The scorer
verifies the training source and dataset digests, chooses weights on validation
and writes numeric ensembles and JSON reports. It never replaces installed weights.
`Training` in [particle_training.py](../battery/ml/particle_training.py) exposes steps,
collocation points, width, temporal scale, nested label counts, loss weights and seeds.
The paired presets live in [particle_fit.py](../benchmarks/particle_fit.py).
