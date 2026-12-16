# Can an SPMe correction recover DFN parameters?

## Decision before the run

In the [T4 study](physics-learning.md), the direct SPMe fit reached a bound on all eight noisy DFN cases. A model mismatch can push an optimizer into a bound even if its derivatives are accurate. Test that hypothesis on two new fixed recipes at 0.925 times nominal current. Use synthetic Chen2020 data only. Keep the original cross-family transfer decision separate.

1. Generate six fresh four-coordinate draws, shared across pulse and wave. Use seed 271829 for evaluation and 271828 for 24 separate calibration draws. Use identical q bounds of ±0.25, two starts and a maximum of 32 function evaluations per start. Generate clean DFN voltage and a paired copy with 0.25 mV independent Gaussian noise per sample. Keep the clean and noisy groups separate.
2. Compare direct DFN, direct SPMe, SPMe plus a fixed nominal voltage difference, SPMe plus the nominal difference and its first derivative, and the latter with a fitted quadratic remainder. Each correction is calibrated separately on the exact current recipe. Only the quadratic model uses the 24 paired calibration solves per backend. Never use evaluation draws to adjust the model.
3. Score all methods on matched observations with both models locally resolved at the truth under the existing sensitivity criterion. Report excluded cases, all failures, bound hits, median absolute log error pooled over coordinates and the per-coordinate medians. Retain unresolved cases for diagnosis. Compare held-out voltage, Jacobian and Fisher errors as well.
4. The primary comparison is the noisy group. Require at least four supported draws per family, at least 10% lower median error than uncorrected SPMe in each family, fewer bound hits and no additional failed fits or starts. Prefer the simplest passing correction. Require a further 10% error reduction per family and no increase in failures or bound hits over that simpler option to justify a more expensive calibration. DFN is the matched-model control. No gate on clean data or generalization claim beyond the two recipes.

## Confirmation plan after selection

Freeze the tangent correction, selected on the 0.925 study. Return to the previous Colab amplitude of 0.90 with 12 fresh draws (seed 271830) and fresh 0.25 mV noise, shared across methods. Compare direct SPMe and both saved Colab residual operators, each with and without replacing the nominal SPMe response and derivative with DFN's. Keep network weights fixed. Require at least eight supported pairs, 10% lower error, fewer bound hits and no extra failed fits or starts for each corrected method relative to its own baseline on both families. No tuning or additional DFN training. This confirms parameter-draw generalization on known recipes. It does not test unseen current families.

## Outcome

**Use the first-order correction for these synthetic recipes.** All three corrections passed against uncorrected SPMe. Adding the sensitivity difference to the voltage offset reduced noisy recovery error by another 28% on pulses and 25% on waves. The quadratic model achieved smaller forward errors but increased the noisy pulse recovery error. This decision is specific to the simulated Chen2020 problem.

For each recipe, evaluate both models at the nominal log ratios, q = 0. Add the following difference to each trial SPMe voltage, using the same log-coordinate order for the two Jacobians.

$$
\Delta V(q) = V_{\mathrm{DFN}}(0)-V_{\mathrm{SPMe}}(0) +
[J_{\mathrm{DFN}}(0)-J_{\mathrm{SPMe}}(0)]q.
$$

Add the bracketed term to the SPMe Jacobian. The correction needs one nominal sensitivity calculation per model per recipe. Reuse the same coefficients across draws and optimizer calls. The neural operators already have an explicit nominal voltage and tangent. Replacing that pair leaves their trained nonlinear terms unchanged.

### Selection at 0.925 amplitude

All six draws passed the local screen for each family. The smallest singular values of the noise-weighted Jacobians were 10.04 for pulse and 25.52 for wave, against a cutoff of 10. Central differences at the center agreed to within 0.00011 relative error per column. The table shows median absolute log-parameter error and the number of noisy fits reaching any bound.

| Method | Pulse clean | Pulse noisy | Wave clean | Wave noisy | Noisy bound hits / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct SPMe | 0.10470 | 0.10143 | 0.09384 | 0.10232 | 11 |
| Offset only | 0.01116 | 0.02421 | 0.00356 | 0.01573 | 1 |
| Offset and tangent | 0.00230 | 0.01751 | 0.00097 | 0.01176 | 0 |
| Plus learned quadratic | 0.00134 | 0.02402 | 0.00034 | 0.01089 | 0 |
| Direct DFN | <0.00001 | 0.01584 | <0.00001 | 0.01072 | 0 |

The first-order correction reduced median voltage RMSE from 2.192 to 0.010 mV on pulses and from 1.364 to 0.006 mV on waves. Median relative Fisher error fell from 0.502% to 0.117% and from 0.358% to 0.075%, respectively. The [selection evidence](evidence/dfn-comparison.json) includes per-coordinate errors, both simulation recipes, numerical checks and artifact digests.

### Confirmation at 0.90 amplitude

Use the [CLI study weights](evidence/physics-learning-cli.json) with no retraining. Of 12 draws shared between families, pulse rows 10 and 11 (zero-based) failed the local screen. All wave draws passed. The primary scores below use the supported draws. Each arrow shows the same method before and after correction.

| Baseline | Pulse error, 10 draws | Wave error, 12 draws | Bound hits / 22 |
| --- | ---: | ---: | ---: |
| Direct SPMe | 0.10998 → 0.02590 | 0.07108 → 0.00733 | 20 → 2 |
| Voltage-trained operator | 0.10533 → 0.03177 | 0.06412 → 0.01451 | 16 → 2 |
| Jacobian-trained operator | 0.11353 → 0.02710 | 0.06354 → 0.01324 | 19 → 3 |

The [confirmation evidence](evidence/dfn-confirmation.json) also includes all 24 observations. Including the two weak pulse cases gives 61 → 11 bound hits across 72 fits per condition. All 120 selection fits and 144 confirmation fits converged from both starts. This leaves uncertainty about the parameters of any individual cell. The local screen uses synthetic truth and cannot be applied directly to an unknown cell.

## Reproduce and verify

Install the ML extra, then use a fresh directory. The first stage saves reusable controls. The second scores all candidate corrections and records the decision. After verifying that the tangent was selected, run the confirmation with the archived Colab checkpoints. The CLI run and this benchmark can use different Python environments. Keep the local code and solver versions fixed across the commands below.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
study=examples/generated/my-dfn-study
python -m benchmarks.discrepancy_reference "$study"
python -m benchmarks.discrepancy "$study"
python -m benchmarks.verify_discrepancy "$study"
python -m benchmarks.confirm_discrepancy examples/generated/t4-001/battery-physics-results.zip "$study/confirmation"
python -m benchmarks.verify_discrepancy "$study"
```

The first two stages are independent of the Colab archive. The confirmation command defaults to the exact recorded CLI ZIP digest. For another trusted [study run](physics-learning.md#run-from-a-terminal-or-python), supply its verified archive and pass its recorded `archive_sha256` via `--sha256`. The code checks the pinned revision, settings, parameter order, recipes and split before loading weights. Use `--workers 1` for serial execution on a smaller machine. The recorded study used four local CPU workers. The two calculation stages took about 344 and 128 seconds. Confirmation took 94 seconds. Timings include concurrent work on the host.

Use the correction independently of file storage and the benchmark.

```python
from battery.ml.discrepancy import calibrate, fit_correction
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.solver import Simulator

spec = DiscrepancySpec()
low = Simulator(spec.recipe("pulse", "SPMe"), COORDINATES)
high = Simulator(spec.recipe("pulse", "DFN"), COORDINATES)
data = calibrate(low, high, spec)
response = fit_correction(data, spec, "tangent").bind(low)
```

Pass `response` to the existing `fit_parameters` function with matching observations, `low.reference` and `spec.fit`. The default calibration skips all 24 quadratic draws.

## Engineering review and next decision

| Status | Decision and evidence |
| --- | --- |
| Decided | Keep the fixed-recipe correction opt-in. [Regression tests](../tests/test_modeling_discrepancy.py) cover sign, analytic derivatives, calibration and evaluation separation, matched recipes, bound and failure rules and changing only the neural tangent. |
| Decided | Preserve clean controls, exclusions, elapsed times, both optimizer attempts and the frozen network archive identity. [Replay](../benchmarks/verify_discrepancy.py) checks saved digests and reconstructs scores and decisions without training. |
| Accepted risk | Twelve fresh draws, one chemistry and calibration on each exact recipe limit generalization. The original cross-family transfer criterion remains open. No measured-cell inverse fit has been validated. |
| Next | Test whether a small library of nominal differences interpolates to held-out amplitudes without a DFN calibration at the new current. Compare against exact calibration and uncorrected SPMe on fresh draws. The research maintainer owns a later decision on transfer to unseen waveform families. |
