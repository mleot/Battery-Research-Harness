# LG M50 transfer voltage on cells 03 and 04

This report overlays measured LG M50 voltage on transfer cells 03 and 04 against the frozen cell 02 calibration and, on the discharge-start window, the frozen residual.

## What ran

1. **Fetch measured traces.** Verified the Chen et al. Maccor files for cells 03 and 04 by SHA-256 and converted discharge current to charging-positive amperes.
2. **Replay calibrated SPMe.** Used the packaged cell 02 calibration curve with predict_cell on 401 knots ending at the first sample at or above 4.01 Ah withdrawn. Predictions were interpolated to the native samples between 0.5 and 4.0 Ah.
3. **Replay frozen residual.** Called predict_measured in dynamic mode on the native samples through 1200 s. The same window also received the prior cell 02 calibration.
4. **Score and plot.** Wrote 32 figures of measured voltage against the calibrated prediction and the frozen residual.

## Inputs

Chang-Hui Chen, Ferran Brosa Planella, Kieran O'Regan, Dominika Gastol, W. Dhammika Widanage and Emma Kendrick published the [LG M50 experimental data](https://doi.org/10.5281/zenodo.4032561) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The report includes selected discharge currents with reversed sign, times relative to the first loaded sample and voltage samples from the scoring windows.

- doi: `10.5281/zenodo.4032561`
- source_sha256:

```json
{
  "03": "fcc13423786d6044f3ec41b1b278fb1d42ff55018666be743243f7c34b1b98cb",
  "04": "e1cbb60e79911824d5559f12db8e8ecdd4781d077a45f5b1ecbcf103aa271d9e"
}
```

- training_cell: `02`
- transfer_cells:

```json
[
  "03",
  "04"
]
```

- steps:

```json
[
  7,
  12
]
```


## Method settings

```json
{
  "calibration_knots": 401,
  "calibration_score_ah": [
    0.5,
    4.0
  ],
  "calibration_tool": "predict_cell",
  "current_convention": "charging_positive",
  "residual_definition": "1000 * (V_prediction - V_measured)",
  "residual_horizon_s": 1200,
  "residual_tool": "predict_measured"
}
```

## Diagnostics and fallbacks

- Rested voltage slightly exceeded the fitted endpoint. Initial SOC was capped at full charge.
- No fallback.

## Results

Calibration RMSE in mV on the 0.5–4.0 Ah samples:

- Cell 03 at 0.5 A: calibrated 0.4215 mV, bias -0.2970 mV, peak 1.5690 mV, 840 samples.
- Cell 03 at 2.5 A: calibrated 3.1843 mV, bias -3.1539 mV, peak 4.3938 mV, 168 samples.
- Cell 04 at 0.5 A: calibrated 0.5514 mV, bias 0.4709 mV, peak 1.2419 mV, 841 samples.
- Cell 04 at 2.5 A: calibrated 3.5236 mV, bias -3.5106 mV, peak 4.5146 mV, 168 samples.

Discharge-start RMSE in mV through 1200 s:

- Cell 03 at 0.5 A: frozen residual 0.5349 mV, calibrated 1.3977 mV, nominal SPMe 9.3804 mV, 41 samples.
- Cell 03 at 2.5 A: frozen residual 4.3081 mV, calibrated 5.3096 mV, nominal SPMe 17.7657 mV, 44 samples.
- Cell 04 at 0.5 A: frozen residual 0.5081 mV, calibrated 1.2957 mV, nominal SPMe 9.2907 mV, 41 samples.
- Cell 04 at 2.5 A: frozen residual 4.2371 mV, calibrated 5.1898 mV, nominal SPMe 17.8346 mV, 44 samples.

## Figures

### Calibration voltage overview

![Calibration voltage overview](fig01-cal-voltage-overview.svg)

Measured and calibrated SPMe voltage in V versus time in h on cells 03 and 04 at 0.5 A and 2.5 A. Calibrated SPMe is the dashed blue trace.

Applicability: Full-discharge calibration window from 0.5 to 4.0 Ah withdrawn.

### Calibration residual overview

![Calibration residual overview](fig02-cal-residual-overview.svg)

Calibrated residual in mV, defined as 1000 × (V_calibrated − V_measured), versus time in h.

Applicability: Residuals use the recorded 0.5 to 4.0 Ah scoring samples.

### Residual-start voltage overview

![Residual-start voltage overview](fig03-dyn-voltage-overview.svg)

Measured voltage, frozen residual, calibrated SPMe and nominal SPMe in V versus time in s. Calibrated SPMe is dashed and the frozen residual is dotted.

Applicability: Discharge-start window through 1200 s after the first loaded sample.

### Residual-start residual overview

![Residual-start residual overview](fig04-dyn-residual-overview.svg)

Frozen-residual and calibrated residuals in mV versus time in s.

Applicability: Residuals are prediction minus measured voltage on the native start samples.

### Cell 03 0.5 A current

![Cell 03 0.5 A current](fig05-current-c03-s07.svg)

Measured charging-positive current in A versus time in h for cell 03 at 0.5 A.

Applicability: Maccor discharge current after sign conversion. Current is charging-positive.

### Cell 03 0.5 A calibration voltage

![Cell 03 0.5 A calibration voltage](fig06-cal-voltage-c03-s07.svg)

Measured, calibrated SPMe and nominal SPMe voltage in V versus time in h for cell 03 at 0.5 A. Calibrated SPMe is the dashed blue trace.

Applicability: Scoring samples lie between 0.5 and 4.0 Ah withdrawn.

### Cell 03 0.5 A calibration residual

![Cell 03 0.5 A calibration residual](fig07-cal-residual-c03-s07.svg)

Calibrated residual in mV versus time in h for cell 03 at 0.5 A. Positive residual means the calibrated voltage is higher than measured.

Applicability: Residual is 1000 × (V_calibrated − V_measured).

### Cell 03 0.5 A calibration residual histogram

![Cell 03 0.5 A calibration residual histogram](fig08-cal-histogram-c03-s07.svg)

Histogram of calibrated residuals in mV for cell 03 at 0.5 A. The vertical axis is sample count.

Applicability: Every scored sample between 0.5 and 4.0 Ah is included.

### Cell 03 0.5 A start voltage

![Cell 03 0.5 A start voltage](fig09-dyn-voltage-c03-s07.svg)

Measured, frozen residual, calibrated SPMe and nominal SPMe voltage in V versus time in s for cell 03 at 0.5 A. Calibrated SPMe is dashed and the frozen residual is dotted.

Applicability: Native samples through 1200 s after the first loaded sample.

### Cell 03 0.5 A start residual

![Cell 03 0.5 A start residual](fig10-dyn-residual-c03-s07.svg)

Frozen-residual and calibrated residuals in mV versus time in s for cell 03 at 0.5 A.

Applicability: Residual is 1000 × (V_prediction − V_measured).

### Cell 03 0.5 A start residual histogram

![Cell 03 0.5 A start residual histogram](fig11-dyn-histogram-c03-s07.svg)

Histogram of frozen-residual errors in mV for cell 03 at 0.5 A. The vertical axis is sample count.

Applicability: Every native start sample is included.

### Cell 03 2.5 A current

![Cell 03 2.5 A current](fig12-current-c03-s12.svg)

Measured charging-positive current in A versus time in h for cell 03 at 2.5 A.

Applicability: Maccor discharge current after sign conversion. Current is charging-positive.

### Cell 03 2.5 A calibration voltage

![Cell 03 2.5 A calibration voltage](fig13-cal-voltage-c03-s12.svg)

Measured, calibrated SPMe and nominal SPMe voltage in V versus time in h for cell 03 at 2.5 A. Calibrated SPMe is the dashed blue trace.

Applicability: Scoring samples lie between 0.5 and 4.0 Ah withdrawn.

### Cell 03 2.5 A calibration residual

![Cell 03 2.5 A calibration residual](fig14-cal-residual-c03-s12.svg)

Calibrated residual in mV versus time in h for cell 03 at 2.5 A. Positive residual means the calibrated voltage is higher than measured.

Applicability: Residual is 1000 × (V_calibrated − V_measured).

### Cell 03 2.5 A calibration residual histogram

![Cell 03 2.5 A calibration residual histogram](fig15-cal-histogram-c03-s12.svg)

Histogram of calibrated residuals in mV for cell 03 at 2.5 A. The vertical axis is sample count.

Applicability: Every scored sample between 0.5 and 4.0 Ah is included.

### Cell 03 2.5 A start voltage

![Cell 03 2.5 A start voltage](fig16-dyn-voltage-c03-s12.svg)

Measured, frozen residual, calibrated SPMe and nominal SPMe voltage in V versus time in s for cell 03 at 2.5 A. Calibrated SPMe is dashed and the frozen residual is dotted.

Applicability: Native samples through 1200 s after the first loaded sample.

### Cell 03 2.5 A start residual

![Cell 03 2.5 A start residual](fig17-dyn-residual-c03-s12.svg)

Frozen-residual and calibrated residuals in mV versus time in s for cell 03 at 2.5 A.

Applicability: Residual is 1000 × (V_prediction − V_measured).

### Cell 03 2.5 A start residual histogram

![Cell 03 2.5 A start residual histogram](fig18-dyn-histogram-c03-s12.svg)

Histogram of frozen-residual errors in mV for cell 03 at 2.5 A. The vertical axis is sample count.

Applicability: Every native start sample is included.

### Cell 04 0.5 A current

![Cell 04 0.5 A current](fig19-current-c04-s07.svg)

Measured charging-positive current in A versus time in h for cell 04 at 0.5 A.

Applicability: Maccor discharge current after sign conversion. Current is charging-positive.

### Cell 04 0.5 A calibration voltage

![Cell 04 0.5 A calibration voltage](fig20-cal-voltage-c04-s07.svg)

Measured, calibrated SPMe and nominal SPMe voltage in V versus time in h for cell 04 at 0.5 A. Calibrated SPMe is the dashed blue trace.

Applicability: Scoring samples lie between 0.5 and 4.0 Ah withdrawn.

### Cell 04 0.5 A calibration residual

![Cell 04 0.5 A calibration residual](fig21-cal-residual-c04-s07.svg)

Calibrated residual in mV versus time in h for cell 04 at 0.5 A. Positive residual means the calibrated voltage is higher than measured.

Applicability: Residual is 1000 × (V_calibrated − V_measured).

### Cell 04 0.5 A calibration residual histogram

![Cell 04 0.5 A calibration residual histogram](fig22-cal-histogram-c04-s07.svg)

Histogram of calibrated residuals in mV for cell 04 at 0.5 A. The vertical axis is sample count.

Applicability: Every scored sample between 0.5 and 4.0 Ah is included.

### Cell 04 0.5 A start voltage

![Cell 04 0.5 A start voltage](fig23-dyn-voltage-c04-s07.svg)

Measured, frozen residual, calibrated SPMe and nominal SPMe voltage in V versus time in s for cell 04 at 0.5 A. Calibrated SPMe is dashed and the frozen residual is dotted.

Applicability: Native samples through 1200 s after the first loaded sample.

### Cell 04 0.5 A start residual

![Cell 04 0.5 A start residual](fig24-dyn-residual-c04-s07.svg)

Frozen-residual and calibrated residuals in mV versus time in s for cell 04 at 0.5 A.

Applicability: Residual is 1000 × (V_prediction − V_measured).

### Cell 04 0.5 A start residual histogram

![Cell 04 0.5 A start residual histogram](fig25-dyn-histogram-c04-s07.svg)

Histogram of frozen-residual errors in mV for cell 04 at 0.5 A. The vertical axis is sample count.

Applicability: Every native start sample is included.

### Cell 04 2.5 A current

![Cell 04 2.5 A current](fig26-current-c04-s12.svg)

Measured charging-positive current in A versus time in h for cell 04 at 2.5 A.

Applicability: Maccor discharge current after sign conversion. Current is charging-positive.

### Cell 04 2.5 A calibration voltage

![Cell 04 2.5 A calibration voltage](fig27-cal-voltage-c04-s12.svg)

Measured, calibrated SPMe and nominal SPMe voltage in V versus time in h for cell 04 at 2.5 A. Calibrated SPMe is the dashed blue trace.

Applicability: Scoring samples lie between 0.5 and 4.0 Ah withdrawn.

### Cell 04 2.5 A calibration residual

![Cell 04 2.5 A calibration residual](fig28-cal-residual-c04-s12.svg)

Calibrated residual in mV versus time in h for cell 04 at 2.5 A. Positive residual means the calibrated voltage is higher than measured.

Applicability: Residual is 1000 × (V_calibrated − V_measured).

### Cell 04 2.5 A calibration residual histogram

![Cell 04 2.5 A calibration residual histogram](fig29-cal-histogram-c04-s12.svg)

Histogram of calibrated residuals in mV for cell 04 at 2.5 A. The vertical axis is sample count.

Applicability: Every scored sample between 0.5 and 4.0 Ah is included.

### Cell 04 2.5 A start voltage

![Cell 04 2.5 A start voltage](fig30-dyn-voltage-c04-s12.svg)

Measured, frozen residual, calibrated SPMe and nominal SPMe voltage in V versus time in s for cell 04 at 2.5 A. Calibrated SPMe is dashed and the frozen residual is dotted.

Applicability: Native samples through 1200 s after the first loaded sample.

### Cell 04 2.5 A start residual

![Cell 04 2.5 A start residual](fig31-dyn-residual-c04-s12.svg)

Frozen-residual and calibrated residuals in mV versus time in s for cell 04 at 2.5 A.

Applicability: Residual is 1000 × (V_prediction − V_measured).

### Cell 04 2.5 A start residual histogram

![Cell 04 2.5 A start residual histogram](fig32-dyn-histogram-c04-s12.svg)

Histogram of frozen-residual errors in mV for cell 04 at 2.5 A. The vertical axis is sample count.

Applicability: Every native start sample is included.

## Applicability

- LG M50 constant discharge near 26.7 °C after a two-hour rest.
- Calibration scores use native samples between 0.5 and 4.0 Ah withdrawn.
- The frozen residual is recorded only on the first 1200 s of the 0.5 A and 2.5 A starts.
- The calibrated SPMe in both windows uses each transfer cell’s rested voltage to initialize state of charge. Nominal SPMe and the frozen residual start at a fixed state of charge of 0.999999.
- Measured discharge voltages are used only for scoring and plotting.

## Exclusions

- Training cell 02 is not plotted as a transfer cell.
- The 5.0 A and 7.5 A discharges stay outside this figure set. The residual model does not cover those rates, and the 7.5 A calibration failed the original transfer claim.
- FZJ windows from the residual study are not LG M50 transfer cells.
- Raw Maccor files are not committed.

## Provenance

```json
{
  "calibration_curve_cell": "LGM50_cell02",
  "code_revision": "5347be70da7fc7048ff7391140ad07e27b0d86f9",
  "data_credit": "Chang-Hui Chen, Ferran Brosa Planella, Kieran O'Regan, Dominika Gastol, W. Dhammika Widanage and Emma Kendrick published the [LG M50 experimental data](https://doi.org/10.5281/zenodo.4032561) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The report includes selected discharge currents with reversed sign, times relative to the first loaded sample and voltage samples from the scoring windows.",
  "doi": "10.5281/zenodo.4032561",
  "source_sha256": {
    "02": "650e7f9ac5217b4db158047e50b6b464100b13f4859002421114edebca629b35",
    "03": "fcc13423786d6044f3ec41b1b278fb1d42ff55018666be743243f7c34b1b98cb",
    "04": "e1cbb60e79911824d5559f12db8e8ecdd4781d077a45f5b1ecbcf103aa271d9e"
  }
}
```
