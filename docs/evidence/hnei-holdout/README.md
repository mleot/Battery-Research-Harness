# Predicting voltage on three unseen HNEI cells

## Short review

The average of nine training cells won on all three unseen cells. Its mean voltage RMSE was **15.07 mV**. Data-only training reached 15.59 mV, adaptive annealing 15.62 mV and fixed weighting 16.96 mV. The cells share a nominal 1.5C discharge protocol.

Each bar gives equal weight to each test cell. Shorter is better.

![methods](fig01-methods.preview.jpg)

*Figure 1. Mean cell voltage RMSE in mV on d, j and s. The training mean has the shortest bar.*

## Normal review

Read these plots directly. The [method guide](../../hnei-holdout.md) contains the equations, original HNEI and Battery Archive citations and replay commands.

### Keep cells together

We fit cells a, b, c, e, f, l, n, o and t. Cells g and p chose the hybrid. All cycles from d, j and s stayed out of both stages. The model sees cycle age, nominal charge removed and a relaxation feature. No voltage from the new cell enters prediction.

We sampled processed cycles 1, 51, 101, 151, 201, 251, 301 and 351. Each trace starts at the first recorded loaded sample. Follow the measured line and two predictions across 1,200 s at 20 s spacing.

![drive](fig02-drive.preview.jpg)

*Figure 2. Cell d on processed cycle 351. Voltage in V versus seconds from the first loaded sample. The two population estimates track each other closely.*

### Compare matched methods

The circuit approximates voltage drop with charge removed and a first-order relaxation. The hybrid adds a penalty for departing from its predicted voltage changes. We ran 600 Adam updates per fit and averaged predictions across three seeds. Annealing had the lowest validation error of the six hybrid policies at 16.34 mV.

For each cell we pooled 488 voltage errors into a single RMSE. The next chart compares the average of the three cell scores.

![methods](fig01-methods.preview.jpg)

*Figure 1. Mean cell voltage RMSE in mV on d, j and s. The training mean has the shortest bar.*

### Check whether one cell drove the result

Read each cluster separately. The blue bar uses measured voltage supervision alone and the orange one adds an adaptive circuit penalty.

![cells](fig03-cells.preview.jpg)

*Figure 3. Voltage RMSE in mV by held-out cell. Differences between cells exceed the differences between the three predictors on each cell.*

All entries below are voltage RMSE in mV.

| Predictor | d | j | s | Mean |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 21.89 | 19.17 | 4.16 | 15.07 |
| Circuit | 25.80 | 23.72 | 14.88 | 21.47 |
| Data | 22.07 | 19.28 | 5.43 | 15.59 |
| Fixed | 22.82 | 20.17 | 7.90 | 16.96 |
| Annealing | 22.18 | 19.43 | 5.25 | 15.62 |

The mean won consistently. The extra penalty helped relative to fixed weighting but the adaptive model and data-only model were close. The sample of three test cells limits the conclusion to this split.

### Scope and checks

All 112 windows were distinct. Measured current ranged from −4.204 to −4.194 A, supporting the 1.5C filename over conflicting 1C metadata. The first sample already reports 0.001–0.049 Ah discharged. The 25 °C label describes the study group. The source can impute and renumber cycles. No fallback was applied.

This is transfer at matched cycle ages under one load. It does not measure future aging or individual calibration. See the [run report](report.md) for the recorded scores and captions, [numerical record](report.json) for trajectories, gradients and source checks and [saved weights](weights.npz) for replay.
