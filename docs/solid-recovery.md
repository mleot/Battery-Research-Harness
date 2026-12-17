# Solid-phase coupling, measured replay and inverse recovery

## Criteria before scoring

Freeze the three learned reaction networks, grid and calibration method. Add the
solid equations and calibrate their voltage disagreement on the same 48 cases.
Score all 72 previously used test cases. This is a paired extension on a known
benchmark. Report surface concentration and voltage errors separately.

Use 12 non-overlapping 1,200 s windows of Faraday step 7 beginning at 9,600 s
and six FZJ step 29 windows. Use measured current, the nominal 5 Ah Faraday basis
with initial full charge, and fixed Chen2020 parameters. No evaluation voltage
is used to tune the networks or fallback. Compare deployed outputs to SPMe.
Treat FZJ as an out-of-domain fallback test.

For inverse recovery use two independent, reciprocal pulse/wave transfer sets
with eight draws per direction. Use 0.25 mV synthetic noise, identical starts,
bounds and noise draws for each model, and screen before fitting. Require
at least 10% lower median log-parameter error in each direction with no extra
failed fits. Report unidentifiable directions and boundary hits separately.

## Using the interfaces

The [multi-condition interface](coupled-ensemble.md) accepts `mode="solid"`
for the new model. The envelope, optional concentration output and automatic
physics fallback carry over. The installed predictor card includes runnable
synthetic examples for replay and inverse recovery. The `simulation` extra
suffices for local execution. The optional adapters use `api` and `mcp`.

| Purpose | Python SDK or MCP name | HTTP POST | CLI flag |
| --- | --- | --- | --- |
| Forward simulation | `predict_cell` | `/v1/predictions` | `--request` |
| Score timed observations | `replay_cell` | `/v1/replays` | `--replay` |
| Estimate two radii | `fit_particle_radii` | `/v1/fits/radii` | `--fit-radii` |

```python
from battery.tools.cell import (
    PredictionRequest, RadiusRequest, ReplayRequest, describe_predictor,
    fit_particle_radii, predict_cell, replay_cell,
)

card = describe_predictor()
profile = PredictionRequest(mode="solid", initial_soc=0.5, current_a=[-0.8] * 81)
prediction = predict_cell(profile)
print(prediction.status, prediction.diagnostics)
if prediction.prediction:
    print(prediction.prediction.used, prediction.prediction.uncertainty)

examples = card.synthetic_examples
replay = replay_cell(ReplayRequest.model_validate(examples["replay_cell"]))
recovery = fit_particle_radii(RadiusRequest.model_validate(examples["fit_particle_radii"]))
print(replay.score)
if recovery.recovery and recovery.recovery.fit:
    print(recovery.recovery.fit.estimates)
```

The synthetic examples use the same 21-point SPMe pulse. The generating
log radius ratios are +0.08 and −0.08. Replay scores nominal radii, while
the fit estimates them. Both CLI flags also accept `-` for JSON on stdin.

```sh
python -m battery.tools.predict --replay battery/tools/examples/replay.json
python -m battery.tools.predict --fit-radii battery/tools/examples/fit-radii.json
```

Start `python -m uvicorn battery.tools.api:app --host 127.0.0.1` for
[interactive examples](http://127.0.0.1:8000/docs). For MCP start
`python -m battery.tools.mcp_server /path/to/catalog --modeling` and use the
matching object under `describe_predictor` → `synthetic_examples` as arguments.

- Replay takes a `profile` and `samples` with `time_s` and `voltage_v`.
  Samples share the simulation time origin and must be inside the profile.
  Voltage predictions are linearly interpolated to the observations. Scores
  weight samples equally. Positive bias means predicted voltage is high.
  A caller-supplied `source_sha256` records provenance. The benchmark verifies
  actual file bytes separately. The replay handler warns with
  `indicator_exceeded` when a retained prediction's RMSE exceeds its synthetic
  indicator. This retrospective check never switches the engine after scoring.
- Inverse requests take a `profile`, aligned `observations_v` and optional
  `fit` settings. Set the first two `log_ratios` for known diffusivities,
  leave the radii zero, and use `fit.starts` to change the optimization starts.
  Choose `spme`, `dfn`, `coupled` or `solid`. The standalone residual head is
  excluded. The solver screens the full Jacobian and the two radius columns at
  nominal radii. Unresolved radii prevent fitting. Bounded least squares uses
  analytic PyBaMM derivatives including the neural term. Learned modes average
  three voltages and Jacobians at each evaluation. A failed or uncertain
  optimum triggers a complete physics refit. The voltage disagreement
  indicator does not quantify parameter uncertainty. Inspect the screen,
  failed starts and boundary diagnostics as well. Solid fits can take minutes.

## Physical change and checks

The learned reaction density now drives two processes during integration.
The existing electrolyte source stays in place. For each electrode the
[particle extension](../battery/simulation/solid.py) solves radial diffusion
of the concentration deviation at 20 through-thickness positions with six
shells each. The initial deviation and center flux are zero. The surface
gradient is −δj/(F a D), with volumetric reaction deviation δj in A/m³,
active area per volume a = 3ε/R, and particle diffusivity D. This
superposition uses the constant Chen2020 diffusivities. The neural model
still sees electrode-average particle states and evolving electrolyte
means. No separate solid network was trained. The local particles change
the voltage through the spatial mean of each electrode's nonlinear OCP
shift. The SPMe kinetic and transport terms stay in place. The local
deviations do not feed back into the reaction network as extra inputs.

The predictor checks shell bounds and a maximum absolute spatial mean
deviation of 1e-6 mol/m³ per shell, in addition to the existing lithium,
flux and temperature checks. [Tests](../tests/test_modeling_solid.py)
reconstruct the OCP shift independently, compare both radius derivatives
to finite differences and reject a deliberately unbalanced particle field.

Median errors on the 72 paired test profiles, including fallbacks

| Model | Voltage RMSE, mV | Negative surface RMSE, mol/m³ | Positive surface RMSE, mol/m³ |
| --- | ---: | ---: | ---: |
| SPMe | 0.4535 | 98.949 | 38.095 |
| Corrected | 0.0557 | 25.771 | 4.108 |
| Electrolyte coupling | 0.2880 | 98.949 | 38.095 |
| Electrolyte and solid coupling | 0.2791 | 9.755 | 6.020 |

The solid spread threshold was 0.03518 mV. It retained 68/72. The SDK
replay verified all 216 mode and case combinations against the selected
model's voltage and concentration fields. These are comparisons to DFN.
No spatial concentrations were measured in the cell records.

## Measured replay

The [benchmark](../benchmarks/measured_ensemble.py) checks both BDF digests
before normalization. For Faraday it restores discharge polarity with the
[verified adapter](cycle-capacity.md) and uses only preceding current to
calculate each initial SOC. It fixes temperature at each window's starting
ambient reading. For FZJ the existing step-edge recipe infers initial SOC
from the starting voltage as an OCV approximation, then excludes that sample
from scoring. Native observations are scored after the beginning of each
window through 1,200 s, including 480 Faraday and 7,212 FZJ samples.

Median window RMSE in mV

| Record | SPMe | DFN | Corrected | Coupled | Solid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faraday, 12 windows | 52.02 | 52.20 | 52.20 | 52.09 | 52.09 |
| FZJ, 6 windows | 51.23 | 50.63 | 51.23 | 51.23 | 51.23 |

All 36 Faraday learned predictions exceeded their synthetic error indicator
and all were slightly worse than SPMe. The three learned modes fell back to
SPMe in all six FZJ windows because the current and time grid were outside
the envelope. This verifies routing only.

**Exploratory follow-up.** Bias was positive in every Faraday window.
A continuous SPMe simulation from SOC 0.999999 at the initial ambient
temperature still had large errors. After inspecting the original results,
we used the first four windows to estimate one signed bias per model and
subtracted it on the last eight. Windowed SPMe went from 56.28 to 9.47 mV
using a 46.99 mV offset. Continuous SPMe went from 66.33 to 11.20 mV.
All three learned modes ended near 9.47–9.48 mV. This control also changes
the temperature and sampling history. The chronological split is exploratory
within one discharge. No offset is applied by the predictor.

**Decided.** Keep the learned modes opt-in. The maintainer should require
separate cells and independent SOC, capacity and voltage calibration before
considering a learned default or a measured error bound.

## Reproduction

Use the `ml` extra for the complete benchmark and the pinned BDF files
listed in [the starter](../examples/bda_starter.py). The coupled weights
are already packaged. No training or remote compute is required.
Use new directories for new simulations and inverse results. The measured
benchmark reads original BDF files locally and reports only aggregate
errors, conditions, identifiers and diagnostics.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
run=examples/generated/solid-new
fits=examples/generated/solid-fit-new
python -m benchmarks.condition_data "$run"
cp battery/tools/conditions.npz "$run/"
python -m benchmarks.condition_evaluate "$run"
python -m benchmarks.condition_verify "$run"
python -m benchmarks.measured_ensemble /path/to/bda-canonical-0.2.0 > "$run/measured-control.json"
python -m benchmarks.solid_inverse "$fits"
python -m benchmarks.solid_report "$run" "$fits" > "$run/report.json"
```

Generation and calibration hashes need to match the pinned release.
[Case-level evidence](evidence/solid-recovery.json) includes predictions'
errors, source digests, diagnostics, inverse Jacobian screens and all starts.
The release uses the training and evaluation splits described in the
[original study](coupled-ensemble.md). The inverse examples use independent
draws from seed sequence (95263, trial index).

## Inverse pilot

The 400 s period pulse and wave at 0.24 scale, 75% SOC and 25 °C both
failed the four-coordinate local uncertainty screen. At the nominal SPMe
point their weakest noise-scaled singular values were 1.05 and 1.69
against a threshold of 10. Restricting the fit to R_n and R_p yielded
325.82 and 223.27. The two diffusivities were therefore fixed at their
true Chen2020 values. The conditional radius fit is a narrower question
than simultaneous four-parameter identification.

For each trial generate a DFN trajectory at log radius ratios independently
drawn from [−0.20, 0.20]. Add 0.25 mV independent Gaussian noise and fit
that source trajectory from (0, 0) and (−0.15, 0.15), with bounds ±0.25
and up to 16 evaluations per start. Score the estimated radii against
known truth and separately evaluate voltage on the opposite noiseless
DFN waveform at the same truth. Both protocol families were represented
in earlier network training. The transfer is of fitted parameters to a
different waveform, not a test of training on only one family. As in the
original pilot the median pools absolute errors across coordinates and
paired cases. A pass requires eight paired fits per direction, at least
10% reduction in each pooled median and no additional failed fits or starts.

| Fit → transfer | Pooled SPMe | Pooled solid | Reduction | Transfer voltage RMSE, SPMe → solid |
| --- | ---: | ---: | ---: | ---: |
| Pulse → wave | 0.009032 | 0.006956 | 23.0% | 0.0672 → 0.0259 mV |
| Wave → pulse | 0.006321 | 0.004225 | 33.2% | 0.1311 → 0.0742 mV |

| Fit → transfer | Negative radius error, SPMe → solid | Positive radius error, SPMe → solid |
| --- | ---: | ---: |
| Pulse → wave | 0.016535 → 0.011562 | 0.001017 → 0.001266 |
| Wave → pulse | 0.016888 → 0.010649 | 0.001807 → 0.001834 |

**Decision.** The conditional two-radius pilot passed the pooled criterion.
There were 16 paired fits, no failed fits or starts, no bound hits and no
fallbacks during fitting or transfer. Median negative radius error decreased
and median positive radius error increased in both directions. Keep both
coordinate results visible. All full four-parameter screens were unresolved.
The small synthetic experiment does not establish joint identification or
recovery on real cells. The solid optimizer took about 106–187 s per case
under concurrent CPU load, excluding screening and transfer prediction.
