# Wider neural corrections on measured M50LT drives

[Illustrated review](evidence/drive-scale/README.md) · [Scores](evidence/drive-scale/report.md) · [Run record](evidence/drive-scale/report.json)

Increasing width helped some seeds, with little change in median error. The wider
networks still failed two in-range profiles and exceeded the training peak on
two others. No model replaces the default predictor.

## Reproduce on one CPU thread

Prepare the two pinned TU Berlin archive ranges using the
[drive-cycle instructions](drive-cycles.md#reproduce) if they are absent.
The training command accepts an existing verified cache and a new JSON path.
It does not download data or allocate cloud compute.

```sh
python -m pip install -e '.[ml]' Pillow
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
python -m benchmarks.drive_scale examples/generated/tu-berlin build/drive-scale/report.json
python -m benchmarks.drive_scale_figures build/drive-scale
python -m unittest discover -s tests -p 'test_modeling_drive_scale.py'
```

Figure generation also needs `rsvg-convert`. It renders the registered experiment
with fixed axes and fails if curves leave their ranges. The command writes SVGs,
archive PNGs and JPEG previews. The narrative is a reading copy of the recorded run.

The [runner](../benchmarks/drive_scale.py) accepts `--recipe FILE` with a JSON
[Recipe](../battery/ml/drive_scale.py), including widths, update count, learning
rate, seeds and the concentration input switch. For example, this smaller paired
test writes scores only. The default figures require the full recorded design.

```json
{
  "architectures": [
    {"kind": "mlp", "width": 32},
    {"kind": "mlp", "width": 96}
  ],
  "seeds": [17, 41],
  "updates": 50
}
```

## Inputs, targets and model boundary

The [original drive protocol](drive-cycles.md) defines the cell assignments,
sign convention, resting state and exact native-knot extraction. Train on
NMC063 only. The four 300 s windows provide 13,200 measured voltage labels.
The reader opens the eight evaluation members from NMC068 and NMC069 after
all networks and ridge coefficients are frozen. Those two cells have been
inspected in previous studies. The comparison is exploratory, with no independent
confirmation cell and no claim of population generalization.

1. Drive isothermal PyBaMM Chen2020 SPMe with measured current at 25 °C,
   initial charge fraction 0.999999 and initial solver step 1e-7 s. Current
   is positive during charging. Only discharge and idle occur in this study.
2. At each native knot use current and three current histories with 10, 60
   and 300 s decay constants. Include the odd quadratic counterpart of each
   channel, as in the dynamic ridge baseline. The state-aware versions also
   read simulated particle surface, particle average and electrolyte
   concentrations for each electrode, six scalar channels in mol/m³.
3. The multilayer perceptron (MLP) receives all 14 current and concentration
   channels at the present knot. The time-delay network (TDNN) concatenates
   the present channels with interpolated copies delayed by 0.1, 1 and 5 s.
   Queries before onset take the initial value. The current-only TDNN uses
   eight channels at each of those times. All variants use SPMe voltage as
   their baseline. Simulated state is read-only. Neither the measured
   voltage nor measured SOC is a network input.
4. Standardize each column with the training windows alone. Optimize mean
   squared error of the residual target, 1,000 times measured minus simulated
   volts divided by 20 mV. Three fully connected hidden layers use SiLU.
   A scalar linear output times 20 gives a correction in mV. Divide by
   1,000 and add to simulated terminal voltage. No correction feeds back
   into the SPMe equations.
5. Use five seeds with identical random index schedules across variants.
   Each update draws 64 knots with replacement from each of the four drives.
   Run 350 AdamW updates with learning rate 0.002 and weight decay 0.01.
   Score the last update without checkpoint selection. Weight counts vary,
   so the grid matches update and sample budgets, not computational cost.

## Comparison and interpretation

Compute RMSE over all 3,300 native samples on each profile. Average the eight
profile RMSEs equally within each seed, then report the median and range
across seeds. Paired differences subtract the reference score at the same
seed before taking the median. The five seeds measure optimization variation
on the same data. They do not increase the number of independent cells.

The original per-drive target requires at least 10% lower RMSE than both
SPMe and the static correction, with no current peak beyond 7.775406 A.
For diagnosis only, score every network on both over-peak drives. The guarded
score substitutes complete nominal SPMe traces on those drives, which is
also the default behavior of `Fitted.predict`. The comparison with dynamic
ridge is descriptive. No hyperparameter or checkpoint was selected by a
held-out score. Width and feature ablations also change the parameter count.

The [record](evidence/drive-scale/report.json) preserves source, batch and
trained-weight hashes, training curves, full-precision per-seed scores and
one downsampled illustration. Weights are regenerated by the experiment.
Times are local wall times and include optimizer initialization. Total run time
also includes verification, solves and scoring. It excludes documentation and
plot rendering.

Jiaqi Yao, [Lithium-Ion Battery Drive Cycle Dataset](https://doi.org/10.14279/depositonce-21133),
Technische Universität Berlin, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This study selects short starts, fits voltage residuals and illustrates every
sixth sample from one evaluation drive. The original archive stays external.
