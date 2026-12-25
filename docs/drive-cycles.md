# Independent LG M50LT drive-cycle validation

**The model missed the all-profile gate.** The learned voltage correction
reduced RMSE relative to SPMe on six of eight held-out drives. Four of eight
met both the improvement target and the training peak-current guard.
The result leaves the default predictor unchanged.

## Measurements and split

Jiaqi Yao, [Lithium-Ion Battery Drive Cycle Dataset](https://doi.org/10.14279/depositonce-21133),
Technische Universität Berlin, 2024. The [publisher](https://depositonce.tu-berlin.de/handle/11303/22332)
licenses the data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The study selects short segments and derives calibration coefficients and
summary scores. The [evidence](evidence/drive-cycles.json) includes source
digests. The figure snapshot includes 300 s measured excerpts from each
held-out drive. The source CSV files remain in the publisher’s archive.

- Fit once on cell NMC063 and its four drives BCDC, LA92, HHDDT and IM.
  Freeze the coefficients before reading labels from NMC068 and NMC069.
  Their eight drive names are also unseen. Cell and drive effects are confounded.
- Use the publisher's split measurements at 25 °C. The LG M50LT variant
  differs from the M50 used in the [constant-load study](measured-dynamics.md).
  Its high-current motion lies outside that study's scope. Reuse the feature
  design with a new fit, leaving the original guard and coefficients intact.
- Each run follows a full charge and two-hour rest. Start at the knot before
  current first falls below −0.1 A, ruling out appreciable prior load
  (absolute throughput at most 0.001 Ah). HHDDT has 648 s of leading idle.
  Keep the next 300 s at native timestamps, including closely spaced samples
  near command changes. Score all 3,300 knots per drive with equal sample
  weight. Initial SOC is fixed at 0.999999. Neither measured voltage nor
  publisher-derived SOC enters prediction.
- The publisher trims early regeneration. These windows cover idle and
  discharge only. Reject charging above 0.01 A, discharge above 10 A,
  gaps above 0.11 s and incompatible conditions. With the publisher's
  4.93 Ah nominal rating, training peak rates span 0.262–1.577 C and
  held-out peaks span 0.257–1.578 C. Ambient temperature is the chamber
  setting. The isothermal SPMe uses fixed 25 °C throughout. It omits
  self-heating and explicit cooling. Sensor temperature is unused.

## What was learned

[Drive calibration](../battery/ml/drive_cycles.py) adds an intercept to
the [measured current basis](measured-dynamics.md). Fit residual voltage
in mV relative to nominal Chen2020 SPMe at the native knots. The solver
starts with a 0.1 µs step for closely spaced command changes. All four
drives receive equal weight. Offset-only fits a single mean residual,
static adds instantaneous current and its odd quadratic term, and dynamic
adds the same terms for currents filtered over 10, 60 and 300 s. Ridge
regularization is 0.001 A² on coefficients in mΩ. The intercept is
unpenalized. All corrections affect terminal voltage only.

Require at least 10% lower RMSE than **both** nominal SPMe and the matched
static fit on each drive. A peak above the training maximum of 7.7754 A
also disqualifies that drive. The benchmark explicitly opts into those
diagnostics. Ordinary holdout prediction refuses them.

| Cell | Drive | Peak A | SPMe mV | Offset mV | Static mV | Dynamic mV | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| NMC068 | CSHVC | 7.022 | 10.945 | 12.131 | 15.562 | 13.302 | Worse than SPMe |
| NMC068 | FTP-72 | 7.690 | 11.512 | 15.359 | 17.545 | 14.260 | Worse than SPMe |
| NMC068 | FTP-75 | 7.735 | 15.534 | 11.330 | 10.593 | 6.994 | Pass |
| NMC068 | HWFET | 7.782 | 11.114 | 14.129 | 12.117 | 5.515 | Above peak |
| NMC069 | US06 | 7.779 | 11.422 | 11.258 | 8.854 | 6.002 | Above peak |
| NMC069 | PDTCB | 4.289 | 10.255 | 10.503 | 8.129 | 4.627 | Pass |
| NMC069 | PDMHC | 1.269 | 19.536 | 4.381 | 4.251 | 1.300 | Pass |
| NMC069 | OCTBC | 6.841 | 18.928 | 10.463 | 7.516 | 5.796 | Pass |

The two failed profiles show an overcorrection. Signed bias changed from
+6.94 to −8.04 mV on CSHVC and from +4.50 to −9.38 mV on FTP-72. Even
the passing FTP-75 profile retains a 131.5 mV peak absolute residual.
These short, one-sided windows cannot establish accuracy over full
discharges, regeneration, aging or another temperature.

## Reproduce

```sh
python -m pip install -e '.[simulation]'
export OMP_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
python -m benchmarks.drive_cycles examples/generated/tu-berlin --download > drive-cycles.json
python -m unittest discover -s tests -p test_modeling_drive_cycles.py
```

The [adapter](../benchmarks/drive_cycles.py) downloads two verified byte
ranges totaling about 52 MB from the original ZIP, covering the 25 °C
split measurements and central directory. It opens only the named CSV
members in a temporary sparse archive. Omit `--download` to use the
verified local cache. A server ignoring the exact requested range or
a changed digest stops the run.

The committed current, voltage and residual figures for the eight held-out
drives are in [`evidence/tu-berlin-drives/`](evidence/tu-berlin-drives/).
See [`tu-berlin-drives.md`](tu-berlin-drives.md).

## Replay the measured traces

After preparing the verified cache above, run
`python -m benchmarks.measured_inspector CACHE measured.html` with the same
cache directory. This repeats the eight held-out simulations and checks the
source hashes, scores, conditions and promotion flags. Open the self-contained
file to toggle voltage predictions, select a drive and inspect individual
current and voltage samples. The export includes measured data and credits
the TU Berlin dataset and its license. Only the correction uses fitted
coefficients. The measured series is never a forecast input.
