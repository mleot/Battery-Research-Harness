# LG M50 transfer voltage figures

The [calibration study](measured-calibration.md) and the
[discharge residual study](measured-dynamics.md) already record scores for
held-out cells 03 and 04. This report adds the inspectable voltage figures
those studies did not commit. The report includes selected measured current
and voltage samples. The original Maccor CSV files stay out of Git.

## What the figures compare

Fit remains frozen on cell 02. Cells 03 and 04 are transfer cells. Two
windows are plotted because the two studies scored different intervals.

1. **Full-discharge calibration.** `predict_cell` replays each discharge on
   401 knots ending at the first sample at or above 4.01 Ah withdrawn,
   using the packaged cell 02 curve.
   Voltage is scored on the native samples between 0.5 and 4.0 Ah. The
   figures overlay measured voltage, calibrated SPMe and nominal SPMe.
2. **Discharge-start residual.** `predict_measured` applies the frozen cell
   02 residual on the native samples through 1200 s. The same window also
   shows the prior calibration and nominal SPMe.

Residuals are `1000 × (V_prediction − V_measured)` in mV. Current is
charging-positive. The calibrated SPMe in both windows uses each transfer
cell’s rested voltage to initialize state of charge. Nominal SPMe and the
frozen residual start at a fixed state of charge of 0.999999. Only scoring
and plotting use the measured discharge voltages.

A committed snapshot is in
[`docs/evidence/lg-m50-transfer/`](evidence/lg-m50-transfer/).

## Figures

| Figure | Content |
| --- | --- |
| Overviews | Four-panel voltage and residual plots for both windows |
| Current | Measured current versus time for each transfer discharge |
| Calibration voltage, residual, histogram | Full-discharge comparison on the 0.5–4.0 Ah samples |
| Start voltage, residual, histogram | First 1200 s against the frozen residual and the prior calibration |

Axis labels use PyBaMM-style units next to the axis. Plots have no title.
On voltage overlays the calibrated trace is dashed and drawn on top of the
measured trace, so the two series stay distinguishable when they overlap.
The frozen residual is dotted on the start-window voltage plots.
The 5.0 A and 7.5 A discharges are omitted: the residual model does not
cover those rates, and 7.5 A failed the original calibration transfer claim.

## Reproduce

Install the simulation extra. Download the Chen et al. files if needed.
Choose an empty output directory.

```sh
python -m pip install -e '.[simulation]'
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
python -m benchmarks.m50_transfer_report examples/generated/calibration-data \
  examples/generated/lg-m50-transfer --download
```

The command refuses to plot if a measured cell 03 or 04 file is missing.
It does not substitute a synthetic trace.

The measured dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Chang-Hui Chen, Ferran Brosa Planella, Kieran O'Regan, Dominika Gastol,
W. Dhammika Widanage and Emma Kendrick published the
[experimental validation data](https://doi.org/10.5281/zenodo.4032561).
