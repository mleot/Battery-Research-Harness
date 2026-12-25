# HNEI whole-cell transfer, version 1

The average of nine training cells had the smallest voltage error on each of three unseen cells. This comparison estimates one population curve for each cycle and protocol. It gives the predictor no measurements from the new cell.

## Frozen protocol

1. Verify BatteryLife v10 HNEI.zip (SHA-256 in report.json). Group all observations by physical cell suffix. Fit a, b, c, e, f, l, n, o and t. Validate on g and p. Reserve d, j and s until weights, predicted curves and the hybrid selection are saved. No cells were removed from this release.
2. Use processed cycles 1, 51, 101, 151, 201, 251, 301 and 351. Interpolate terminal voltage every 20 s from the first recorded loaded sample through 1,200 s. All 112 windows are distinct. Each test cell contributes 488 voltage comparisons. The measured range was −4.204 to −4.194 A with a maximum gap of 12.039 s. The first sample already reports 0.001–0.049 Ah discharged. The nominal incremental throughput over the window is 1.4 Ah. Initial offset may affect the comparison.
3. Fit a mean curve at each cycle and a constrained first-order circuit approximation using training cells only. Fit a voltage network with no circuit loss and six versions with a circuit penalty. Use 600 Adam updates at 0.005 per fit and average predictions across seeds 113, 127 and 139. Save gradients at 13 updates per fit.
4. Choose the hybrid by lowest mean validation cell RMSE. Annealing scored 16.34 mV. Score one RMSE per test cell over all cycles and times. Average these three errors with equal weight. Positive signed error means overprediction.

## Test voltage RMSE in mV

| Predictor | d | j | s | Mean |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 21.89 | 19.17 | 4.16 | 15.07 |
| Circuit | 25.80 | 23.72 | 14.88 | 21.47 |
| Data | 22.07 | 19.28 | 5.43 | 15.59 |
| Fixed | 22.82 | 20.17 | 7.90 | 16.96 |
| Annealing | 22.18 | 19.43 | 5.25 | 15.62 |

Annealing improved on fixed weighting. Neither neural approach improved on the training mean. The gap between data and annealing is small relative to cell variability. There was no fallback. These three test cells cannot establish a general ranking across conditions or chemistries.

## Figure captions

1. Mean cell voltage RMSE in mV on d, j and s. The training mean has the shortest bar.
2. Cell d on processed cycle 351. Voltage in V versus seconds from the first loaded sample. The two population estimates track each other closely.
3. Voltage RMSE in mV by held-out cell. Differences between cells exceed the differences between the three predictors on each cell.

## Source and scope

HNEI via Battery Archive and the processed BatteryLife v10 release. The study group denotes 25 °C. No cell temperature is inferred. The archive name and measured current support 1.5C on nominal 2.8 Ah. We ignored the conflicting processed 1C discharge metadata. The upstream pipeline can replace cycles and renumber them. This tests transfer at matched cycle ages, with no claim of forecasting future degradation, recovering internal states or validating other loads.

See the method guide for citations and equations. report.json records code hashes, input provenance, per-window checks, validation scores, prediction arrays, resampled test values and gradient histories. weights.npz contains numerical tensors for all 21 fits.
