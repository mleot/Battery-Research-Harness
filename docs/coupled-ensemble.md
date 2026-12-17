# Multi-condition prediction and live coupling

Use this for synthetic Chen2020 forward predictions. For the lowest median
voltage error in this experiment, choose `corrected`. To study how a neural
term changes the evolving electrolyte state, choose `coupled`. Both use the
packaged numerical weights, run locally on CPU and can return concentrations.
The default `spme` and explicit `dfn` modes use only physics.

## One request across four interfaces

Install `python -m pip install ".[simulation]"` for the SDK and CLI.
Add `api` and `mcp` for the optional transports. No PyTorch, Colab login,
dataset, model path or model download is required for local predictions.

### Python

```python
from battery.tools.cell import PredictionRequest, describe_predictor, predict_cell

card = describe_predictor()
request = PredictionRequest(
    mode="coupled",
    initial_soc=0.40,
    temperature_c=25,
    current_a=[0.0] + [-1.0] * 60 + [0.0] * 20,
    fallback="dfn",
    include_fields=True,
)
result = predict_cell(request)
if result.prediction is None:
    raise RuntimeError(result.diagnostics)
p = result.prediction
print(p.requested, p.used, p.fallback_reasons, p.uncertainty)
print(p.voltage_v[-1], list(p.concentrations_mol_m3))
```

### CLI and HTTP

```sh
python -m battery.tools.predict --describe
python -m battery.tools.predict --example | python -m battery.tools.predict --request -
python -m uvicorn battery.tools.api:app --host 127.0.0.1 --port 8000
```

Open [interactive documentation](http://127.0.0.1:8000/docs) for working
examples of correction, live coupling and a forced DFN fallback. Use a
second terminal for the following commands. The server is intended for
local use and has no authentication.

```sh
curl -sS http://127.0.0.1:8000/v1/predictor
curl -sS http://127.0.0.1:8000/v1/predictions -H 'Content-Type: application/json' --data-binary @examples/prediction.json
```

### MCP

Start the existing host with
`python -m battery.tools.mcp_server /path/to/catalog --modeling`.
Call `describe_predictor` with `{}` and pass its `example` object directly
to `predict_cell`. The host still takes a catalog directory. Neither tool
reads measurements or accepts a weight file from the caller. Existing
`simulate_cell` users keep the original solver and sensitivity interface.

### How to read the response

| Setting or result | Meaning |
| --- | --- |
| `time_s`, `current_a` | Linear interpolation. Positive current charges. Omit time for the default 81 samples at 15 s spacing from 0 to 1200 s. |
| `initial_soc`, `temperature_c` | Initial fraction and constant ambient and cell temperature. |
| `log_ratios` | Natural logarithms relative to Chen2020 in negative diffusivity, positive diffusivity, negative radius, positive radius order. Defaults to zeros. |
| `mode`, `fallback` | Choose a model and the physics solver to use if the learned trajectory is rejected. Both default to `spme`. |
| `max_spread_mv`, `error_budget_mv` | Optional stricter disagreement limit and empirical voltage error budget. Zero is allowed. Neither loosens the calibrated threshold. |
| `include_fields` | Off by default. Returns five named time × 20 arrays in mol/m³, at uniform through-thickness cell centers in each region. Two particle surface profiles and three electrolyte regions. |
| `prediction.used`, `fallback_reasons` | One model supplies all time points and all fields. A successful fallback has status `partial`. An incomplete physics solve has status `not_applicable` and no prediction. |
| `prediction.uncertainty` | Describes the learned candidate's voltage even if rejected. Absent when the candidate was skipped or failed. No field error guarantee. |
| `provenance`, `weights_sha256` | Resolved request, method and environment identifiers, plus the digest of the ensemble if loaded. |

The [model card](../battery/tools/cell.py) returns machine-readable limits.
Require the default grid, initial SOC 0.30–0.75, 10–40 °C, no current
reversal, absolute peak at most 1.5 A, knot RMS 0.4–1.1 A and absolute log
ratios at most 0.25 for learned modes. A new profile inside the envelope
can still be unfamiliar. Training peaked at 1.3455 A. Test peaks reached
1.475 A, a modest amplitude extrapolation. Missing or damaged weights, an
invalid candidate, solver failures or failed conservation checks also
trigger physics. The API validates inputs before any solve.

## What the network changes

Both ensembles use current, temperature, the two surface concentrations,
their differences from the corresponding bulk concentrations, the three
regional electrolyte means and four log parameters. The networks have two
32-unit tanh layers. Each seed (83, 97, 109) resamples whole training
trajectories and trains for 1,400 epochs with AdamW.

- **Corrected** runs SPMe once and estimates a voltage residual and 100
  concentration residuals per time sample. The mean fields go through the
  [conservative projection](conservative-feedback.md) with the solid limiter
  enabled. The voltage head is separate from the projected fields.
- **Coupled** evaluates a [symbolic network](../battery/simulation/neural.py)
  inside each PyBaMM right-hand side evaluation. The current electrolyte
  concentrations affect the network, whose output changes their derivatives
  and the subsequent voltage. Each member solves its own trajectory.
  The network predicts four nonconstant cosine coefficients of the volumetric
  interfacial reaction distribution in each electrode. The perturbation to the
  porosity-weighted salt balance is (1 − t₊) times that distribution divided
  by Faraday's constant. Each electrode's perturbation integrates to zero on
  the uniform mesh. The separator receives zero. Solid diffusion remains
  SPMe physics. There is no learned voltage head in this mode.

Training uses DFN electrolyte means and reaction targets to supervise the
coupled vector field directly. Inference uses live SPMe states. Training
does not backpropagate through the PyBaMM time integrator. The coupled
solver does differentiate through its neural term with respect to the four
log parameters. This work evaluates forward prediction. It leaves the
earlier inverse parameter recovery criterion open.

## Decision rule specified before scoring

Fit three members per engine. Take the root mean square of the pointwise
population standard deviations in terminal voltage, in mV. For each engine
independently, reject above its 90th percentile on 48 calibration profiles.
For an optional error budget, add the positive part of the 90th percentile
of calibration (trajectory RMSE minus spread) to that spread. Use the higher
order statistic for both. This is an empirical warning, with no coverage
guarantee. Default fallback is a new SPMe solve. Also report ungated results
and retained losses against SPMe on 72 untouched test profiles, split by SOC.
Do not tune or select an engine on the test rows. No learned path is enabled
in the existing simulator by default.

## Separate challenge after the primary evaluation

Training knot RMS current ranges from 0.4069 to 1.0884 A. For serving,
round outward to 0.4–1.1 A to avoid applying a learned correction around
zero or during sustained strong excitation. All primary calibration and
test cases are inside these limits. Check this additional guard on constant
0.01 A and 1.45 A loads, both signs, 40% and 75% SOC, and all three
temperatures. Compare the rejected candidate to the same SPMe and DFN
profiles to distinguish useful rejections from missed improvements. Keep
the calibrated spread thresholds fixed.

## Results and review

**Intent.** Test the previous 40% SOC failure across more operating
conditions and expose an opt-in, auditable way to reject a learned trajectory.
[Case-level evidence](evidence/coupled-ensemble.json) includes data hashes,
training settings, uncertainty, errors, SDK replay and the separate challenge.

The 240 synthetic training trajectories use pulses and waves at initial
SOC 0.30, 0.45, 0.60 and 0.75. Calibration uses staircases and chirps at
0.35, 0.50, 0.65 and 0.72. The final test uses different staircase and
chirp recipes at 0.40 and 0.75 with three independent parameter draws per
condition. All sets include both current signs and 10, 25 and 40 °C.
Calibration and test share profile families. The 72 cases reuse recipes
and are not 72 independent waveform families.

Median trajectory voltage RMSE against DFN in mV, with SPMe fallback

| Initial SOC | Cases | SPMe | Corrected raw | Corrected served | Coupled raw | Coupled served |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40% | 36 | 0.4547 | 0.0440 | 0.0502 | 0.2790 | 0.2790 |
| 75% | 36 | 0.4535 | 0.0624 | 0.0694 | 0.2789 | 0.2880 |
| Both | 72 | 0.4535 | 0.0536 | 0.0557 | 0.2789 | 0.2880 |

Both candidates improved all 72 cases. Each gate accepted 34/36 at 40%
and 26/36 at 75%. The two gates use different thresholds, 0.06236 mV
for corrected and 0.02487 mV for coupled. Rejecting useful candidates
increased mean RMSE from 0.0807 to 0.1569 mV for corrected and 0.2675 to
0.3100 mV for coupled. Actual error exceeded the empirical indicator on
6/60 and 9/60 retained cases respectively. The indicator is not an upper bound.

Median concentration RMSE over time and space in mol/m³, after routing

| Profile | SPMe | Corrected | Coupled |
| --- | ---: | ---: | ---: |
| Negative surface | 98.949 | 25.771 | 98.949 |
| Positive surface | 38.095 | 4.108 | 38.095 |
| Negative electrolyte | 3.438 | 0.517 | 0.518 |
| Separator electrolyte | 1.269 | 0.282 | 0.282 |
| Positive electrolyte | 1.910 | 0.334 | 0.273 |

**Decided.** Keep physics as default, guard learned modes with both the
operating envelope and spread. On constant 0.01 A loads the ungated
correction was worse than SPMe 10/12 times and the coupled result was
worse 6/12 times. Disagreement alone caught none. The RMS guard routed
all 12 to SPMe for each mode. It also rejected all 12 improvements at
constant 1.45 A per mode. A future relaxation needs independent evidence
at both extremes. Measured-cell validation and uncertainty on individual
fields remain open for the research maintainer.

**Acceptance checks.** All 144 public SDK results matched the expected
decisions, voltages within 1e-8 V and concentrations within 1e-5 mol/m³.
[Regression tests](../tests/test_modeling_adaptive.py) compare live
sources with direct NumPy predictions, check zero regional mean within
1e-12 mol/m³/s and compare the four voltage derivatives with centered
differences at a 0.002 log step (relative norm below 0.002). A DFN
rest-to-ramp example initially failed IDA startup. A 1e-7 s initial step
in the prediction adapter resolved it. Forced DFN fallback matches the
direct DFN response. [MCP integration](../tests/test_modeling.py) exercises
the tools over stdio.

## Reproduce the study

Install the `ml` extra. Use a new output directory. The optional Colab
command uploads the training split and training code, retrieves weights
and stops the temporary T4. Leave out `--colab` to train on CPU. The
release was trained on a Tesla T4. Retraining can produce different weights.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
run=examples/generated/conditions-new
python -m benchmarks.condition_data "$run"
python -m benchmarks.condition_train "$run" --colab
python -m benchmarks.condition_evaluate "$run"
```

For a release replay, generate the splits with the recorded environment
and copy `battery/tools/conditions.npz` into the run directory in place
of the training command. Evaluation checks the training archive hash.
The following checks exercise the packaged model. They do not install or
change weights from a fresh training run.

```sh
python -m benchmarks.condition_verify "$run"
python -m benchmarks.condition_challenge > "$run/challenge.json"
```

## Follow-up

The [solid-phase and measured study](solid-recovery.md) adds a third learned
mode using the same reaction networks, a separate calibration and two new
tools. The current evaluation and release verification commands include all
three learned modes. The original two-mode results above remain unchanged.
