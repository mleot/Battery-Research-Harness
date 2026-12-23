# Nonlinear SPMe electrolyte and terminal voltage

## Decision before scoring

**Intent.** Extend the [anode diffusion comparison](particle-study.md) to a causal
whole-cell model. Test whether residual supervision helps predict nonlinear
electrolyte transport and whether that improves voltage at the terminals.

**Synthetic criteria.** Train on 1, 8 or 64 nested PyBaMM labels. Use three paired
initializations, an independent pool of 512 virtual drives and a fixed loss balance.
Fit voltage disagreement thresholds only on 24 validation profiles. Freeze the
64-label ensembles for serving. Score all raw arms against direct SPMe on 12 new
pulse trains, 12 chirps and eight constant currents. A hybrid win requires lower
pooled voltage RMSE and electrolyte RMSE than both single-loss controls at the
same label budget, with no failures. Include the linearized baseline. Never replace
a failed test with a fallback and count it as a learned result.

**Measured criteria.** Use the existing cell 02 calibration unchanged. On cells 03
and 04, score all original voltage samples from 0.5 to 4.0 Ah withdrawn at 0.5 and
2.5 A. Compare to nominal and calibrated direct SPMe, with identical current
history per configuration. Also check the six separate FZJ discharge/rest windows
with nominal Chen2020 parameters. Report unguarded errors and failures. Only
claim improved measured performance if a single method beats matched direct
SPMe in every in-range LG discharge and on median FZJ error. Keep direct SPMe
as the default regardless of these results.

## Results and decision

All 21 models finished on one Colab T4. Each row below uses the mean prediction
of three members, scored over all 32 test profiles and 121 time samples. The salt
metric includes 60 electrolyte cells. The linear baseline uses the same nonlinear
voltage function as every learned mode. Label count refers to complete simulated
trajectories used for gradient updates. No measured voltages were training targets.

| Supervision | Profiles | Voltage RMSE (mV) | Salt RMSE (mol/m³) |
| --- | ---: | ---: | ---: |
| Linear baseline | 0 | 0.7629 | 19.844 |
| Physics | 0 | 0.1443 | 2.754 |
| Data | 1 | 0.2009 | 5.561 |
| Hybrid | 1 | 0.1410 | 2.703 |
| Data | 8 | 0.1228 | 4.339 |
| Hybrid | 8 | 0.1377 | 2.702 |
| Data | 64 | **0.0620** | 2.669 |
| Hybrid | 64 | 0.0985 | **2.197** |

Only the one-label hybrid met the joint criterion. Its advantage over residual-only
training was small relative to between-seed variation. The higher-budget results
show why terminal voltage alone is an incomplete test of the internal state.
[Per-seed and profile-family results](evidence/nonlinear-spme.json) include all arms,
training settings, validation thresholds and digests.

**Guard behavior.** On these same synthetic profiles, 7/32 physics, 4/32 data and
4/32 hybrid candidates passed the validation-derived spread threshold. Two of
the seven accepted physics predictions exceeded their error indicators. The
thresholds use the existing 90th percentile rule on 24 separate smoother and
piecewise drives. We retained them after seeing the challenging profiles.
Coverage is limited and the indicator is not a bound. The table reports raw
results before any gate or solver fallback.

### Measured voltage

The [measured report](evidence/nonlinear-spme-measured.json) compares identical
inputs for each solver on a 5 s grid. LG M50 profiles start at the beginning of
the discharge. Voltage is interpolated back to native observation times between
0.5 and 4.0 Ah withdrawn. Weights are frozen and the only calibration comes from
[the original cell 02 fit](measured-calibration.md). Both reference and candidate
receive the same capacity, initial SOC and voltage adjustments when calibrated.

| Cell | Discharge | Direct nominal | Direct calibrated | Physics calibrated | Data calibrated | Hybrid calibrated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 03 | 0.5 A | 57.090 | 0.422 | 0.424 | 0.422 | 0.423 |
| 04 | 0.5 A | 57.698 | 0.549 | 0.546 | 0.549 | 0.548 |
| 03 | 2.5 A | 58.816 | 3.183 | 3.137 | 3.167 | 3.148 |
| 04 | 2.5 A | 58.409 | 3.523 | 3.477 | 3.507 | 3.488 |

Values are RMSE in mV. The uncorrected linear electrolyte even gave lower calibrated
errors at 2.5 A (2.770 and 3.107 mV), despite having the largest synthetic state
error. Cancellation with other model errors is a possible explanation.

For the [FZJ measurement windows](conservative-feedback.md#measured-voltage-check),
we inferred SOC from the initial rested voltage and excluded it from scoring.
All methods used the same 5 s current samples, so sub-step edges differ from the
earlier replay. Median RMSE on the six 1,200 s windows at 25 °C was 50.550 mV
for direct SPMe, 50.528 for physics, 50.542 for data and 50.532 for hybrid.
Measured data do not validate internal concentrations. These raw replays deliberately
extrapolate beyond the supported duration and some initial SOC limits.

**Decided.** All measured comparisons completed. No operator met the measured
criterion. Keep calibrated LG predictions on direct SPMe. Reserve the learned modes
for experiments, especially when comparing the internal electrolyte field.
**Open.** The next measured study should estimate cell-specific dynamics from
training-cell pulses and validate on separate cells with changing current.
The present LG recordings support only a constant-discharge comparison.

## What is learned

1. [The simulation layer](../battery/simulation/spme_operator.py) discretizes the
   pinned Chen2020 SPMe. It extracts the two linear solid diffusion blocks and
   the linearization of salt transport around 1 mol/L. Exact matrix exponentials
   advance these blocks under linearly interpolated charging-positive current.
   Local temperature is held fixed. In this parameter set the salt diffusivity
   depends on concentration and has no explicit temperature term.
2. [The operator](../battery/ml/spme_dynamics.py) uses six locations from the
   current-driven linearized electrolyte state. Quadratic and cubic features
   include causal exponential memories with 6 s and 30 s time constants.
   A 48-unit tanh branch and learned spatial basis predict a correction at 60
   finite-volume centers. Subtracting its pore-volume-weighted mean conserves
   salt. All inputs vanish at initialization. No future current, solved reference
   salt field or measured voltage enters a prediction.
3. The [training loss](../battery/ml/spme_training.py) uses the full nonlinear
   salt balance. For normalized salt c, A the linearized transport matrix and
   z the linear response, the correction d = c − 1 − z satisfies
   `d' = A d + A g(c)`. Adjacent differences of g equal the concentration
   jump times the fractional change in harmonic face diffusivity. Material
   resistance weights include porosity and mesh widths. The residual integrates
   this equation with g linearly interpolated between adjacent 5 s samples.
   The spatial operator matches PyBaMM and time integration is approximate.
4. Supervised training minimizes concentration and terminal voltage MSE. To
   backpropagate efficiently, use a local voltage gradient from PyBaMM, adjusted
   along the reference correction to match both linear-state and reference
   voltages. At evaluation and in the SDK, PyBaMM's full nonlinear terminal
   voltage expression consumes both particle states, predicted electrolyte and
   current. Each member produces its own voltage before averaging. The reference
   data generator rejects discrepancies above 2 µV with reference salt supplied.
5. All arms share this physical architecture. Data supervision omits the residual
   loss. Physics training omits labels. Hybrid training adds both. The loss scales
   are 0.01 mol/L for salt and residual and 0.5 mV for voltage, with weights 1, 10
   and 1 respectively. Each step samples four virtual profiles and four nested
   labels with replacement for the applicable arms. Three initializations share
   data and batch draws. Training used 3,000 Adam steps per model, multiple
   temperatures (15, 25, 35 °C) and initial SOC values (0.40, 0.55, 0.70).

## Run a prediction

Install the simulation extra. The numeric weights work without PyTorch.
Use the same request with the SDK, CLI, MCP `predict_cell` or HTTP
`POST /v1/predictions`. The model card exposes `transport_example` and
`transport_envelope`. Measured comparisons use `replay_cell` or `POST /v1/replays`.

```python
from battery.tools.cell import PredictionRequest, predict_cell

request = PredictionRequest(
    mode="spme_hybrid", initial_soc=0.55, include_fields=True,
    time_s=(0, 5, 200, 205, 350, 355, 600),
    current_a=(0, -1.5, -1.5, 1, 1, 0, 0),
)
result = predict_cell(request)
if result.prediction:
    print(result.prediction.used, result.prediction.voltage_v)
print(result.diagnostics)
```

```sh
python -m battery.tools.predict --transport-example | python -m battery.tools.predict --request -
```

Choose `spme_physics`, `spme_data` or `spme_hybrid`. Give explicit time knots on
multiples of 5 s from zero through at most 600 s. Use up to ±4.5 A, initial SOC
0.4–0.7, 15–35 °C and nominal parameters. The solver checks the dense trajectory
even for sparse output. The entire profile falls back to the requested physics
solver on unsupported conditions, missing coefficients, invalid states or high
disagreement. Inspect `used`, `uncertainty` and `fallback_reasons`. The
`cell_calibration` option remains specific to direct `spme`.

## Reproduce

Use a fresh directory and install `.[ml]`. Omit `--colab` for local CPU training.
The authenticated Colab CLI creates a temporary T4, uploads synthetic training data
in pieces and checks the digest after reassembly. Evaluation data stay local.
The scorer writes a numerical export into the run directory. The measured benchmark
loads the packaged, digest-verified export used in this report.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
run=examples/generated/spme-repeat
python -m benchmarks.spme_data "$run"
python -m benchmarks.spme_train "$run" --colab
python -m benchmarks.spme_score "$run"
python -m benchmarks.spme_measured examples/generated/calibration-data "$FZJ_FILE"
```

Use the [LG M50 files](measured-calibration.md#reproduce) and set `FZJ_FILE` to
`FZJ__INR21700__20250606__HPPC__25degC__Digatron.bdf.csv` from the
[Battery Data Alliance release](https://doi.org/10.5281/zenodo.22230066).
Both adapters verify the source bytes. [Regression tests](../tests/test_modeling_transport.py)
exercise the PDE, voltage mapping, sign, causality, conservation, isolation of
losses, fallback and interface parity.
