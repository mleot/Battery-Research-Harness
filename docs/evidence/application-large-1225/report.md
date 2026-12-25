# High-capacity particle current comparison

At width 200, **mixed training** had the lowest median surface error on the 16 applications. In smooth, rough and mixed order the errors were 5.70%, 4.58%, 2.37%. On 24 fresh switching profiles the errors were 11.13%, 9.06%, 8.31%. All nine networks received 1,200 updates.

The inputs cover 600 s at 1 Hz and begin at 50% SOC and 25 °C. PyBaMM 26.12.1.0 generated Chen2020 SPM reference fields at 21 radial samples. All three training distributions used 1,000 labels and 10,000 virtual traces. The mixtures include equal counts of smooth loads, pulses, steps and reversals. Each Gaussian pool uses one length scale, 1 or 0.1.

We held width 200, temporal scale 100, 5,000 collocation pairs and seeds 41–43 fixed across distributions. The DeepONet has 320,200 parameters and sees the full planned current. At each step we draw 100 labeled and four virtual profiles. We minimize the sum of 1,000 times field loss, 0.1 times diffusion loss and the surface flux loss. All nine fits finished before test data were loaded.

For each profile we divide mean absolute error by the reference surface concentration range. We average across profiles and take the median across seeds. Parentheses show the minimum and maximum across seeds.

| Test | Smooth (%) | Rough (%) | Mixed (%) |
| --- | ---: | ---: | ---: |
| 16 applications | 5.70 (5.45–6.78) | 4.58 (4.27–4.82) | 2.37 (2.34–2.39) |
| 24 switching | 11.13 (10.79–13.54) | 9.06 (9.03–9.88) | 8.31 (8.02–8.49) |
| 16 smooth | 2.74 (2.71–3.43) | 5.34 (4.90–6.75) | 3.29 (3.08–3.54) |
| 16 rough | 9.45 (8.98–10.36) | 6.70 (6.48–7.55) | 7.48 (7.43–7.59) |
| Constant | 4.70 (4.54–5.89) | 1.55 (1.39–1.71) | 1.66 (1.57–1.69) |
| Pulse | 6.49 (6.47–7.19) | 5.83 (5.49–6.28) | 2.94 (2.90–2.96) |
| Staircase | 6.75 (6.33–7.33) | 4.24 (4.18–4.38) | 2.63 (2.60–2.64) |
| Reversal | 4.87 (4.45–6.71) | 6.87 (5.87–6.91) | 2.34 (2.11–2.35) |

Figure 1. Surface NMAPE (%) across the same test archives. Dots show medians, lines span three seeds.

Figure 2. First four labeled mixed profiles in A. Positive current charges the cell. The horizon is 600 s.

Figure 3. Negative particle surface concentration in mol/m³ on the −2.5 A pulse. The current returns to zero at 300 s. Seed 41.

CPU fitting took 661.67 s in total, excluding the reference solves and scoring. All nine model hashes and every per-profile score passed a separate CPU reload and exact replay. There were no exclusions, ensembles or physics fallbacks. The run recorded loss and gradient diagnostics at 21 steps per fit. PyBaMM warned about its six-node default. The reference uses ten nodes as in the pilot. PyTorch issued deprecation warnings during derivative evaluation.

The evaluation archive matches the pilot byte for byte. This compares training distributions within a recipe. Across recipes we changed network width, temporal features, loss weights, sampling and training pool size together. These numbers cannot isolate a width effect. The 16 application traces represent just four shapes at four signed amplitudes. The mixed model sees related shapes. This simulated surface result is separate from measured voltage accuracy.

[Brendel et al., §3.3 and Appendix B](https://doi.org/10.1007/s13218-026-00943-x) motivated the shorter Gaussian length scale, label budget and field weight. Our 1,200 steps cover 0.24% of the paper’s 500,000-step rough schedule. This is an early comparison. The extra mixed distribution extends the paper.

[Full run record](report.json) · [Method](../../application-mixtures.md)

```sh
python -m benchmarks.application_mixtures prepare build/large-input --high-capacity --workers 3
python -m benchmarks.application_mixtures fit build/large-input build/large-output --high-capacity --steps 1200
```
