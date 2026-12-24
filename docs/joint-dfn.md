# Can sensitivity weighting and spatial supervision improve parameter recovery together?

## Plan before evaluation

Keep the [state-informed](state-informed.md) inputs and compare four training objectives on matched networks. Use voltage error alone as the primary control, then add either a penalty on the estimated log-parameter shift or spatial supervision or both. Keep the previous recipe-specific DFN tangent as a separate reference. Test on two new ten-level staircases and two new phase-shifted frequency sweeps. Use six fresh log-parameter draws shared by the four profiles, with independent 0.25 mV Gaussian noise per observation shared by all methods.

- Primary inverse criterion. Require at least eight matched, locally resolved observations in each family. Use the existing sensitivity screen at synthetic truth on both solvers. Require the joint model to reduce pooled median absolute log error at least 10% relative to the voltage control in each family, with no extra failed fits or starts. Report all attempts and bound hits. Retain the calibrated reference unless the joint model also clears this threshold against it.
- Spatial criterion. On all test trajectories at known parameters, require at least 10% lower median profile RMSE than uncorrected SPMe in every region and family. Report five regions separately. Compare joint training with spatial supervision alone.
- Report forward voltage RMSE and the separate effects of each loss. Use three matched seeds, averaged before scoring. Never fit normalization or model weights on held-out trajectories. Any additional noise analysis is secondary.

## Decision

**Use the spatial output for synthetic reconstruction studies. Keep the calibrated tangent as an inverse benchmark.** The joint model passed the spatial criterion in all ten comparisons. The inverse target was missed on both current families. The [evidence](evidence/joint-dfn.json) records settings, individual coordinate errors, failure counts, source and artifact hashes, and results for both endpoints.

| Training objective or reference | Staircase log error | Sweep log error | Staircase RMSE, mV | Sweep RMSE, mV |
| --- | ---: | ---: | ---: | ---: |
| Voltage | 0.00558 | 0.00813 | 0.0679 | 0.0445 |
| Voltage and sensitivity penalty | 0.00838 | 0.00747 | 0.0691 | 0.0485 |
| Voltage and spatial targets | 0.00552 | 0.00832 | 0.0681 | 0.0438 |
| Both additions | 0.00822 | 0.00760 | 0.0690 | 0.0487 |
| Recipe-specific tangent | 0.00793 | 0.00616 | 0.0072 | 0.0077 |

Relative to voltage alone, joint training raised median absolute log error 47.3% on staircases and reduced it 6.5% on sweeps. All 24 trajectories passed the sensitivity screen. All 120 fits converged from both starts. One staircase fit each reached a bound with voltage alone, spatial supervision alone and the tangent. Neither sensitivity-weighted arm reached a bound. The tangent uses an additional nominal DFN sensitivity solve for each current profile.

A secondary check used 1,000 paired noise realizations per family, projecting the voltage residual at truth through each ensemble's local Jacobian pseudoinverse. The joint model beat the voltage control by at least 10% in 33.0% of staircase and 22.4% of sweep replicates. These local, unconstrained approximations reuse the same 24 trajectories. They do not establish performance on other cells.

### Reconstructing the DFN fields

Each entry below is the median over 12 trajectories of RMSE across 81 times and 20 spatial positions in mol/m³. Both methods use the same parameters within a comparison. The first two columns per family use synthetic truth. The last column per family repeats the joint prediction at the joint model's noisy parameter estimates.

| Region | Stairs SPMe | Stairs joint | Stairs fitted joint | Sweep SPMe | Sweep joint | Sweep fitted joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Negative particle surface | 440.35 | 28.69 | 29.38 | 446.99 | 27.73 | 28.43 |
| Positive particle surface | 164.86 | 11.47 | 11.56 | 167.02 | 10.74 | 11.81 |
| Negative electrode electrolyte | 32.82 | 3.72 | 3.73 | 33.71 | 3.10 | 3.11 |
| Separator electrolyte | 12.78 | 1.18 | 1.18 | 12.92 | 0.96 | 0.96 |
| Positive electrode electrolyte | 11.30 | 1.06 | 1.06 | 11.65 | 0.84 | 0.84 |

Against uncorrected SPMe, joint training reduced errors by 88.7–93.8% with known parameters and 88.6–93.6% in the secondary comparison at fitted parameters. The spatial-only addition achieved similar gains, including lower positive particle surface error on both families. The evidence supports spatial supervision. The incremental value of sensitivity weighting remains uncertain.

## Wiring and assumptions

The [design](../battery/ml/joint_design.py) uses Chen2020 at 75% initial SOC, isothermal, with 15 s sampling for 1,200 s. Train on ten new parameter draws for each of 16 pulse and sinusoid recipes. Use the same four log ratios and bounds of ±0.25 as before. PyBaMM generates matched spatial profiles at cell centers on each region's grid. The particle surface profiles vary along electrode thickness. Particle interiors are outside this study.

The [network](../battery/ml/joint_network.py) consumes the same 18 causal inputs as the prior state experiment. Two shared 64-unit SiLU layers feed a voltage correction in mV and a second head for 100 through-thickness concentration corrections. Each spatial target is DFN minus SPMe, divided by the training RMS discrepancy for its region. The spatial term is the mean squared normalized error times (0.1 mV)². Only the two spatially supervised arms expose reconstruction. The voltage fit differentiates through the SPMe inputs. The reconstructed profiles are separate outputs and never enter the SPMe state equations.

For sensitivity weighting, let J be the training DFN voltage Jacobian in volts per log ratio, and e the target minus predicted voltage in mV. Solve the damped local inverse for the parameter shift

$$
s=(J^T J + (0.0025)^2 I)^{-1}J^T(0.001 e).
$$

The loss adds the mean squared shift times (3 mV)² to mean squared voltage error. Damping limits amplification along poorly resolved directions. This loss weights the effect of voltage errors on parameter estimates. It does not directly match derivatives. All arms use identical initializations, AdamW with cosine decay from 0.005 and 1,500 full-batch epochs. The three seed predictions are averaged. Training ran on one Colab T4 and evaluation ran locally. Only training code and the synthetic training split went to Colab.

## Reproduce

Install the ML extra and follow the [Colab setup](physics-learning.md#run-from-a-terminal-or-python). Omit `--colab` for local training. Use a new directory. Set fewer workers for lower memory use.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
study=examples/generated/my-joint-study
python -m benchmarks.joint_data "$study"
python -m benchmarks.joint_train "$study" --colab
python -m benchmarks.joint_evaluate "$study" --workers 8
python -m benchmarks.joint_fitted "$study"
python -m benchmarks.verify_joint "$study" > "$study/report.json"
python -m examples.joint_profiles "$study" "$study/profiles.html"
```

For the original unpacked archive run `python -m benchmarks.verify_joint "$study" --compare docs/evidence/joint-dfn.json`. This checks the recorded hashes, input splits and noise, replays both heads at known parameters, checks fitted voltage RMSEs and rescores saved fits. A fresh run will have different timings and may differ numerically. The fitted-field step requires successful joint fits and is secondary to the primary report, which also runs without it.

To use the learned fields independently, supply the validated ensemble and a voltage-only SPMe recipe matching the study conditions.

```python
from pathlib import Path
import numpy as np
from battery.ml.joint_design import joint_recipe
from battery.ml.joint_metrics import reconstruct
from benchmarks.joint_evaluate import load_models

ensemble = load_models(Path("examples/generated/my-joint-study"))["joint"]
result = reconstruct(joint_recipe(("stairs", 0)), np.zeros(4), ensemble)
print(result.corrected_mol_m3.shape)  # (81, 5, 20)
```

## Engineering review

| Status | Decision and evidence |
| --- | --- |
| Decided | Preserve matched objectives and a separate reference. [Regression tests](../tests/test_modeling_joint.py) cover split separation, objective isolation, field alignment, units, derivative accuracy, applicability and T4 cleanup. |
| Accepted risk | Six distinct test parameter vectors, four synthetic discharge profiles and one chemistry limit transfer claims. The field output has no enforced mass conservation, boundary conditions or state feedback. No real-cell inverse or concentration validation was attempted. |
| Open | Before coupling to dynamics, the research maintainer should assess initial and boundary errors, lithium balance and transfer across SOC. For inverse estimation, repeat the noisy fits with more independent draws before selecting another loss. |
