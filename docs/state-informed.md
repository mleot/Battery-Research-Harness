# Do SPMe concentrations help on unfamiliar currents?

## Decision before evaluation

Compare the same causal voltage correction with six concentration channels exposed or masked. Train on pulses and constant-frequency sinusoids. Reserve two eight-level staircases and two frequency sweeps for evaluation. Use the same six new parameter draws on all four test recipes. No evaluation trajectories, fitted normalization or recipe-specific DFN solves enter either network. Compare with raw SPMe and the previous tangent correction, which gets a nominal DFN sensitivity solve per test recipe.

- Primary forward question. On each held-out family, require at least 10% lower median per-trajectory voltage RMSE than both masked and raw SPMe across all 12 trajectories. Average predictions across the three fixed seeds before scoring.
- Inverse question. Add independent 0.25 mV Gaussian noise to each DFN trajectory, shared across methods. Use the previous bounded two-start fit and local sensitivity screen at synthetic truth for both solvers. Require at least eight matched supported observations per family. Require a 10% reduction in pooled median absolute log-parameter error against masked and raw SPMe, with no additional failed fits or starts per family. Report bound hits and all observations separately.
- Retain the calibrated comparator unless the state model also passes the inverse criteria against that method. Compare forward and inverse decisions separately. This is an exploratory synthetic test at one initial state of charge and one chemistry.

## Results

**Concentrations improved voltage predictions on both held-out families. Parameter recovery missed the target on both.** The [recorded evaluation](evidence/state-informed.json) includes all four estimates, exclusions, failure counts, seed results and file hashes. All 24 observations passed the local screen. The 96 fits converged from both starts. Raw SPMe reached a search bound on 18 fits. None of the three corrected methods hit a bound.

| Method | Staircase RMSE, mV | Sweep RMSE, mV | Staircase log error | Sweep log error |
| --- | ---: | ---: | ---: | ---: |
| Raw SPMe | 1.8784 | 1.7733 | 0.10324 | 0.07853 |
| Masked correction | 0.0793 | 0.0564 | 0.00748 | 0.00435 |
| Concentration correction | 0.0673 | 0.0487 | 0.00819 | 0.00450 |
| [Recipe-specific tangent](dfn-discrepancy.md) | 0.0191 | 0.0165 | 0.00316 | 0.00443 |

Relative to masking, access to concentrations reduced median voltage RMSE by **15.1% and 13.6%**. The direction held across all three paired seeds. Pooled median absolute log error rose by 9.4% and 3.4%. Negative particle diffusivity estimates improved on both, while the medians for positive diffusivity and both radii worsened. The tangent had the lowest voltage errors and the lowest staircase parameter error. The masked model had the lowest sweep parameter error in this sample.

### What the network sees

The [design](../battery/ml/state_design.py) uses PyBaMM 26.12.0.0, Chen2020, initial SOC 75%, isothermal, and 81 samples over 1,200 s. Current is charging-positive with linear interpolation. Both arms receive elapsed time, current, previous current, cumulative signed Ah, three exponentially smoothed current histories (30, 120 and 480 s), the trial log ratios for negative and positive diffusivities and radii, and trial SPMe voltage. Histories use only past and present samples. There is no measured voltage input to the network.

At each time, the six additional scalar channels give particle surface concentration averaged across the electrode, volume-average particle concentration and electrode-average electrolyte concentration for each electrode, in mol/m³. The control zeros those channels after training-set standardization. Each arm uses the same three initializations, two 64-unit SiLU layers and 1,500 full-batch AdamW steps. The target is DFN voltage minus SPMe voltage in mV. The [network](../battery/ml/state_network.py) learns a correction to voltage. The SPMe equations still evolve all electrochemical states.

Training used 10 independent draws on each of 16 profiles with varied amplitude and period. The test set uses six fresh draws shared across four held-out recipes. Log ratios are uniform in ±0.25 relative to Chen2020. The networks ran on a Google Colab Tesla T4. Only the training arrays and training code were sent. Simulation, verification and parameter recovery ran locally on CPU.

At each optimizer trial the [hybrid response](../battery/ml/state_response.py) reruns SPMe at the trial parameters. It adds the mean neural correction in volts and differentiates through trial parameters, SPMe voltage and all six concentration traces. A pointwise PyTorch derivative and PyBaMM field sensitivities implement the chain rule. No test DFN labels or concentrations from the unknown true parameters are supplied to an inverse trial. DFN generates the synthetic observations and the separate calibrated comparator. The simulator exposes scalar field Jacobians only on request.

### Secondary noise check

After the inverse result, we tested sensitivity to the noise realization. For each network ensemble, compute its voltage Jacobian at the known parameters and project the voltage residual onto parameter shifts with the Jacobian pseudoinverse. Repeat for 1,000 paired Gaussian noise draws per family, taking each median across the same 12 trajectories and four parameters. These are local unconstrained approximations. The original fitted results and decision stay fixed.

| Family | State model wins | At least 10% gain | Median relative error change | 5th to 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Staircases | 44.9% | 17.9% | +1.9% | −18.4% to +30.1% |
| Frequency sweeps | 64.4% | 40.8% | −6.1% | −31.1% to +28.5% |

The [noise diagnostic](evidence/state-noise.json) also shows the projected clean staircase error rising from 0.00333 to 0.00459 despite lower voltage RMSE. Residuals along weakly identified directions can matter more to inversion than the total voltage error. These fractions describe noise sensitivity on fixed trajectories. They do not measure variation across chemistries, cells, training sets or future recipes.

## Run and verify

Install the ML extra and use a fresh output path. The [Colab CLI setup](physics-learning.md#run-from-a-terminal-or-python) applies to GPU training. Omit `--colab` to train locally. The CLI allocates one T4, downloads weights, then requests release even on errors. If interrupted, use the name saved in `session.txt` with `colab status -s NAME` and `colab stop -s NAME`.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
study=examples/generated/my-state-run
python -m benchmarks.state_data "$study"
python -m benchmarks.state_train "$study" --colab
python -m benchmarks.state_evaluate "$study"
python -m benchmarks.verify_state "$study" > "$study/report.json"
python -m benchmarks.state_noise "$study" > "$study/noise.json"
```

For the original unpacked run, use `python -m benchmarks.verify_state "$study" --compare docs/evidence/state-informed.json`. The replay checks the saved data, training identity and recipe order, reconstructs noisy observations, checks raw and neural voltage predictions within 2 µV, and scores the saved attempts. The comparison also pins the file hashes. Fresh runs have different timings and can differ numerically across backends. Rerun the evaluation in a fresh directory to repeat the optimizer work.

## Review record

| Status | Decision |
| --- | --- |
| Decided | Keep state inputs available for voltage prediction when recipe-specific DFN calibration is unavailable. Retain the tangent comparator for inverse research. [Tests](../tests/test_modeling_states.py) check split separation, masking, signed history, scalar sensitivities, chain rule, failure criteria, noise projection and T4 cleanup. |
| Accepted risk | Only six distinct held-out parameter draws, one SOC and discharge-only profiles. The synthetic screen requires truth. No measured-cell validation or speedup claim. This comparison does not resolve the original DeepONet training objective question. |
| Open | The research maintainer can test a loss that weights residuals by their effect on parameter estimates, using training-only sensitivities, fresh currents and independent noise repeats. Keep voltage and inverse criteria separate. |
