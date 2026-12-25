# Matched particle current experiment

**CPU pilot.** Median surface NMAPE on 16 application profiles was 5.27% for
smooth training, 3.86% for rough and 1.61% for mixed. On 24 new switching
profiles the corresponding scores were 10.05%, 9.18% and 7.56%. Mixed had
lower mean error than both alternatives in each of the three paired fits on
both sets. Each Gaussian training distribution did best on its own test type.

## What ran

1. Solve 120 labels for each training distribution and 72 common evaluation
   profiles with PyBaMM 26.12.1.0, Chen2020 SPM, 50% initial SOC and 25 °C.
   Each 600 s profile starts at rest, with 601 samples and linear interpolation.
   The solver uses ten Galerkin nodes. Training uses 21 radial locations.
2. For each distribution, fit the same 40,368-parameter DeepONet on the labels
   and a separate pool of 1,200 virtual currents. Pair seeds 41, 42 and 43.
   Fit with 1,200 Adam updates, width 48, temporal scale 10 and 512 collocation
   pairs. The loss adds 0.1 times diffusion MSE, boundary MSE and field MSE.
   Each update draws 12 labeled and four virtual currents with replacement.
3. Save all nine models before loading the test trajectories. Evaluate every
   raw model without ensembling, exclusions, physics recovery or tuning.

## Scores

For each current, divide mean absolute surface error over 601 times by the
reference surface concentration range and multiply by 100. Each fit averages
those percentages within a test group. Entries show median (minimum–maximum)
across three paired fits. The range does not estimate statistical confidence.

| Test group | Smooth (%) | Rough (%) | Mixed (%) |
| --- | ---: | ---: | ---: |
| 16 applications | 5.27 (4.12–5.42) | 3.86 (3.20–4.03) | 1.61 (1.57–1.85) |
| 24 switching | 10.05 (8.91–11.44) | 9.18 (8.34–9.60) | 7.56 (6.76–7.78) |
| 16 smooth | 1.78 (1.52–1.99) | 4.04 (2.94–4.50) | 2.11 (1.82–2.27) |
| 16 rough | 8.51 (7.90–9.67) | 7.18 (7.12–7.80) | 7.30 (6.99–7.68) |

The application group uses four shapes at four signed amplitudes each.
Median errors for constant, pulse, staircase and reversal respectively
were 4.48%, 5.62%, 6.65% and 3.53% for smooth training,
1.20%, 4.88%, 4.29% and 5.06% for rough training and
0.99%, 2.24%, 1.60% and 2.08% for mixed training.

## Figures

Figure 1. Surface NMAPE (%) on four held-out sets. Points mark seed medians and lines span the observed range.

Figure 2. First four mixed training currents (A) over 600 s. Positive current charges the cell.

Figure 3. Negative particle surface concentration (mol/m³) versus time (s) for seed 41. The −2.5 A pulse returns to zero at 300 s.

## Diagnostics and scope

All nine networks finished. Summed fit time was 28.55 s on CPU, excluding
reference solves and reporting. The run recorded raw losses, gradient norms,
pairwise cosines and update norms at 21 updates per fit. PyBaMM warned
about overriding its six-node particle default. Ten nodes match the existing
study. PyTorch issued a deprecation warning during derivative evaluation.

The mixed arm changes both sources of training currents together. Current
amplitudes and switching statistics vary between distributions. Results apply
to these pools, three initializations and a full known drive. They do not
establish voltage accuracy, real-cell transfer, streaming performance or
the effect of changing only the labels. The high-capacity preset was not run.

The [run record](report.json) preserves exact scores, the illustrated samples,
fit settings, seeds, hashes and diagnostics. Model and split archives are
local outputs. See the [reproduction steps](../../application-mixtures.md).
