# Synthetic SEI transfer · CPU pilot v1

## Short review

Keep the direct fit as baseline. Skipping cycles reduced solve time by a factor of 3.75 at 2 A and 3.83 at 4 A, with matched-anchor voltage differences below 4.4 µV. The neural estimate cleared the 10% target only from 2 to 4 A. All 96 fits completed. These are synthetic, deliberately stressed cells.

The horizontal bars show median absolute natural-log diffusivity error. Each row starts with the current used to infer the parameter. The other current was reserved for replay.

![Log parameter recovery by current direction](transfer.preview.jpg)

*Median |ln D̂ − ln D|, dimensionless. The neural posterior median leads at 2 A and trails at 4 A.*

## Normal review

Read the recorded figures here. Regeneration is optional. The question is whether resolving fewer cycles preserves voltage accurately enough to learn a distribution over SEI solvent diffusivity D.

### Resolve only the anchors

Start the OKane2022 SPMe at 60% SOC. Each of 20 one-hour sine cycles discharges first in the PyBaMM convention, then charges back with zero net applied charge. Hold all other parameters fixed. Use a log-uniform stress range of 1e−20 to 3e−19 m²/s, deliberately above nominal 2.5e−22 to see growth in 20 hours. At 4 A and the middle log-grid node, compare the loss in mmol at each cycle against five full anchors.

![SEI inventory at full and skipped cycles](anchors.preview.jpg)

*Lithium consumed by SEI in mmol versus cycle number. The five dots track the cycle-resolved reference. Gaps between dots have no accelerated voltage samples.*

The solvent-limited film grows with constant change in squared thickness. Estimate that slope on the previous full cycle. Advance the squared SEI concentration by the same law at fixed surface area. Remove the corresponding lithium uniformly from negative particles, advance throughput and keep fast profiles at the same current phase. Resolve cycles 1, 2, 8, 14 and 20. Reject jumps above 100% relative film growth or outside the negative stoichiometry bounds. A failed projected solve or balance drift over 1e−6 mol triggers full replay. No fallbacks or solve failures occurred. Inventory drift stayed below 6e−14 mol and matched-anchor loss error below 9e−13 mol.

Across 17 paired log-grid solves per amplitude, total full versus accelerated times were 2.124 versus 0.567 s at 2 A and 2.932 versus 0.766 s at 4 A. We alternated order after warm-up. These ratios exclude the shared 0.116 s build, correction, auditing, training and replay. The whole experiment took 31.93 s on CPU.

### Control the forward error

Add the mean reference-minus-accelerated vector from the first, middle and last grid nodes to each accelerated final-cycle voltage. On the other 14 nodes maximum error changed from 0.423 to 0.404 µV at 2 A and from 0.522 to 0.391 µV at 4 A. The full-grid training fallback threshold was 100 µV. At the 16 unseen draws the largest corrected interpolation errors were 58.7 and 54.6 µV, respectively. Even interpolating the full grid gave 58.7 and 54.7 µV. Interpolation matters more than skipping here.

### Learn from voltage and predict the other current

Use 25 terminal voltage samples spaced 150 s apart in cycle 20. For each amplitude independently, draw log D continuously, linearly interpolate the corrected grid and add independent 1 mV Gaussian noise per sample. Standardize each sample position by its training-grid mean and noise-adjusted standard deviation. Two 64-unit SiLU layers predict 96 equal-width log-bin masses. Fit with cross entropy and Adam at 0.004 over 1,200 fresh batches of 256. Use uniform density within bins to extract the median and central 90% interval.

The direct fit minimizes residual sum of squares over the piecewise-linear **full** grid. Independent Bayesian quadrature uses the same full grid, a uniform log prior and the known Gaussian likelihood at 4,096 midpoints. Both baselines share interpolation error. Neither uses neural predictions.

Use seed 1231 for 16 paired unseen log D draws, with independent noise seeds 1233 and 1235. Each direction uses a separate network. Generate source and target traces with fresh cycle-resolved solves. Only the noisy source trace enters inference. Replay each estimate with fresh cycle-resolved physics at the other amplitude against noiseless target voltage.

Compare the three methods horizontally. A shorter bar means closer recovery of the true D.

![Log parameter recovery by current direction](transfer.preview.jpg)

*Median |ln D̂ − ln D|, dimensionless. The neural posterior median leads at 2 A and trails at 4 A.*

| Fit → replay | Method | Median log error | Median replay RMSE (mV) | 90% covered | Median inference (µs) |
|---|---|---:|---:|---:|---:|
| 2 → 4 A | Direct | 0.0582 | 0.194 | — | 35 |
| 2 → 4 A | Bayesian | 0.0554 | 0.178 | 16/16 | 447 |
| 2 → 4 A | Neural | 0.0465 | 0.192 | 16/16 | 153 |
| 4 → 2 A | Direct | 0.0459 | 0.108 | — | 35 |
| 4 → 2 A | Bayesian | 0.0441 | 0.113 | 14/16 | 399 |
| 4 → 2 A | Neural | 0.0501 | 0.107 | 16/16 | 144 |

Network training took 0.845 and 0.411 s respectively. Inference times include point extraction and exclude grid generation, training and full target replay. Median neural replay took 174 and 124 ms. Neural intervals contained every draw. Sixteen draws per direction are too few to establish calibration. The synthetic gate requires at least 10% lower median log error than direct in each direction with no extra failures. It failed in reverse. The original measured transfer gate remains unevaluated by this study.

### Scope and sources

[Cho, Kim and Choi](https://arxiv.org/abs/2612.44188v1) inspired the anchor and inventory treatment. This adaptation uses one mechanism and fixed training-grid discrepancy correction. It omits coupled degradation and iterative posterior correction. [Hassanaly et al.](https://doi.org/10.1016/j.est.2026.123823) motivated amortized inference from voltage. This histogram pilot addresses one known sensitive parameter. It establishes neither multi-parameter identifiability nor field performance, lifetime accuracy or measured-cell coverage.

[report.md](report.md) records the scores and captions. [report.json](report.json) preserves trajectories, source hashes, versions and per-draw scores. From the repository root, with the locked ML environment and telemetry disabled, run `python -m benchmarks.accelerated_inference build/aging` then `python -m benchmarks.aging_review build/aging` with Pillow and rsvg-convert installed. The Markdown interpretation belongs to this snapshot.
