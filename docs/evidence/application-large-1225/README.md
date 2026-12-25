# Does mixed training still help at higher capacity?

## Short review

At width 200, **mixed training** had the lowest median surface error on the 16 applications. In smooth, rough and mixed order the errors were 5.70%, 4.58%, 2.37%. On 24 fresh switching profiles the errors were 11.13%, 9.06%, 8.31%. All nine networks received 1,200 updates.

The smaller recipe scored 1.61% with mixed training on this same application set. The larger recipe missed by more at the same update count. These early scores do not tell us which would win after a long fit.

Read left for smaller errors. Each row holds the test set fixed and compares three training distributions.

![Surface error by training and evaluation load](errors.preview.jpg)

Figure 1. Surface NMAPE (%) across the same test archives. Dots show medians, lines span three seeds.

[Brendel et al., §3.3 and Appendix B](https://doi.org/10.1007/s13218-026-00943-x) motivated the shorter Gaussian length scale, label budget and field weight. Our 1,200 steps cover 0.24% of the paper’s 500,000-step rough schedule. This is an early comparison. The extra mixed distribution extends the paper.

## Full review

The inputs cover 600 s at 1 Hz and begin at 50% SOC and 25 °C. PyBaMM 26.12.1.0 generated Chen2020 SPM reference fields at 21 radial samples. All three training distributions used 1,000 labels and 10,000 virtual traces. The mixtures include equal counts of smooth loads, pulses, steps and reversals. Each Gaussian pool uses one length scale, 1 or 0.1.

We held width 200, temporal scale 100, 5,000 collocation pairs and seeds 41–43 fixed across distributions. The DeepONet has 320,200 parameters and sees the full planned current. At each step we draw 100 labeled and four virtual profiles. We minimize the sum of 1,000 times field loss, 0.1 times diffusion loss and the surface flux loss. All nine fits finished before test data were loaded.

The colored lines are four separate inputs. The pulse and reversal force the model to handle changes in direction or load.

![Current inputs on the first four mixed labels](inputs.preview.jpg)

Figure 2. First four labeled mixed profiles in A. Positive current charges the cell. The horizon is 600 s.

The dashed line marks the transition to rest. Compare the three network traces with the dark PyBaMM reference around that instant.

![Concentration before and after a discharge pulse](pulse.preview.jpg)

Figure 3. Negative particle surface concentration in mol/m³ on the −2.5 A pulse. The current returns to zero at 300 s. Seed 41.

Across all pulse amplitudes the medians were 6.49%, 5.83%, 2.94% for smooth, rough and mixed training.

For each profile we divide mean absolute error by the reference surface concentration range. We average across profiles and take the median across seeds. Parentheses show the minimum and maximum across seeds.

CPU fitting took 661.67 s in total, excluding the reference solves and scoring. All nine model hashes and every per-profile score passed a separate CPU reload and exact replay. There were no exclusions, ensembles or physics fallbacks. The run recorded loss and gradient diagnostics at 21 steps per fit. PyBaMM warned about its six-node default. The reference uses ten nodes as in the pilot. PyTorch issued deprecation warnings during derivative evaluation.

The evaluation archive matches the pilot byte for byte. This compares training distributions within a recipe. Across recipes we changed network width, temporal features, loss weights, sampling and training pool size together. These numbers cannot isolate a width effect. The 16 application traces represent just four shapes at four signed amplitudes. The mixed model sees related shapes. This simulated surface result is separate from measured voltage accuracy.

[Recorded scores and reproduction](report.md) · [Full run record](report.json) · [Smaller pilot](../application-mixtures/README.md)
