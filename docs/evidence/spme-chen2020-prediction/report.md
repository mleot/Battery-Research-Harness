# Chen2020 SPMe prediction versus DFN reference

This report records one synthetic Chen2020 SPMe voltage prediction on the packaged rest / −1 A / rest recipe, compared with a DFN solve of the same recipe.

## What ran

1. **Load recipe.** Used the packaged Chen2020 current from examples/prediction.json: rest, 60 samples at −1 A, then rest, at 40% initial SOC and 25 °C.
2. **Predict with SPMe.** Called predict_cell with mode=spme, include_fields=true, and nominal Chen2020 parameters. Physics is the serving default.
3. **Solve DFN reference.** Called predict_cell with mode=dfn on the same recipe so voltage and concentration figures have a higher-fidelity model reference.
4. **Score and plot.** Computed SPMe − DFN voltage residuals in mV and wrote the journal figure set from the returned trajectories.

## Inputs and recipe

- Recipe: `prediction` revision 1 from examples/prediction.json.
- Samples: 81 over 1200 s.
- Current convention: charging_positive.
- Catalog dataset: none. The run used an explicit synthetic Chen2020 recipe.
- Code revision: `ca0269f5cc7087f13c15ddf18ab54b101b3eda26`.

## Method settings

```json
{
  "include_fields": true,
  "initial_soc": 0.4,
  "log_ratios": [
    0.0,
    0.0,
    0.0,
    0.0
  ],
  "method_version": "1.0",
  "primary_mode": "spme",
  "reference_mode": "dfn",
  "temperature_c": 25.0,
  "tool": "predict_cell"
}
```

## Diagnostics and fallbacks

- No diagnostics.
- No fallback. Both physics solves completed on the requested engines.

## Results

- SPMe used engine: `spme`.
- DFN used engine: `dfn`.
- Voltage RMSE: 0.2816 mV.
- Voltage bias: -0.1942 mV.
- Peak absolute residual: 0.3997 mV.
- End voltage, SPMe / DFN: 3.627572 V / 3.627426 V.

## Figures

### Applied current protocol

![Applied current protocol](fig01-protocol-current.svg)

Figure 1. Charging-positive current in A versus time in s for the Chen2020 rest, −1 A discharge and rest recipe. No samples were excluded.

Applicability: Synthetic explicit current recipe. Current is charging-positive.

### Terminal voltage overlay

![Terminal voltage overlay](fig02-voltage-overlay.svg)

Figure 2. SPMe prediction and DFN reference terminal voltage in V versus time in s on the shared 81-point grid. DFN is a model reference, not a measurement.

Applicability: Chen2020 physics at 25 °C and 40% initial SOC. No measured voltage is plotted.

### Voltage residual versus time

![Voltage residual versus time](fig03-voltage-residual.svg)

Figure 3. Voltage residual in mV, defined as 1000 × (V_SPMe − V_DFN), versus time in s. Positive residual means SPMe voltage is higher than DFN.

Applicability: Residuals use the shared prediction grid. DFN is the higher-fidelity reference.

### Residual distribution

![Residual distribution](fig04-residual-histogram.svg)

Figure 4. Histogram of the 81 voltage residuals in mV. The vertical axis is sample count on the prediction grid.

Applicability: All 81 grid samples are included. This is not a measured-error distribution.

### End-of-discharge concentration profiles

![End-of-discharge concentration profiles](fig05-concentration-end-discharge.svg)

Figure 5. Through-thickness concentration in mol/m³ at the last discharge sample for five named fields. The region coordinate is the uniform cell-center index scaled to a fraction of region thickness.

Applicability: SPMe particle-surface fields are through-thickness averages and appear flat. DFN resolves an electrode-thickness gradient.

### Region-mean concentration versus time

![Region-mean concentration versus time](fig06-concentration-region-means.svg)

Figure 6. Region-mean concentration in mol/m³ versus time in s for the same five fields. Means average the 20 reported cell centers.

Applicability: Means hide through-thickness structure that Figure 5 shows at one time.

## Applicability

- The chemistry is nominal Chen2020 SPMe and DFN at 25 °C.
- The current recipe is synthetic and explicit. No catalog dataset was read.
- DFN is a model reference for residuals. It is not a laboratory measurement.
- Particle-surface concentrations from SPMe are through-thickness averages.

## Exclusions

- Measured cell voltage was not available for this first report path.
- Learned corrected, coupled, and solid modes were not requested.
- No samples were dropped from the 81-point prediction grid.

## Provenance

```json
{
  "dfn": {
    "analysis_id": "5d9b057ce8c341568d9826e88985786e",
    "code_revision": "ca0269f5cc7087f13c15ddf18ab54b101b3eda26",
    "environment_sha256": "b5d8f002532862fb0aed8a38ae02967e0312a8e18f8685522980e14c15c69cfd",
    "executed_at": "2026-12-25T01:20:55.125560Z",
    "input_artifacts": [],
    "input_datasets": [],
    "method_name": "predict_cell",
    "method_version": "1.0",
    "random_seed": null,
    "resolved_config": {
      "cell_calibration": null,
      "current_a": [
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "error_budget_mv": null,
      "fallback": "spme",
      "include_fields": true,
      "initial_soc": 0.4,
      "log_ratios": [
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "max_spread_mv": null,
      "method_version": "1.0",
      "mode": "dfn",
      "rest_s": null,
      "rested_voltage_v": null,
      "temperature_c": 25.0,
      "time_s": [
        0.0,
        15.0,
        30.0,
        45.0,
        60.0,
        75.0,
        90.0,
        105.0,
        120.0,
        135.0,
        150.0,
        165.0,
        180.0,
        195.0,
        210.0,
        225.0,
        240.0,
        255.0,
        270.0,
        285.0,
        300.0,
        315.0,
        330.0,
        345.0,
        360.0,
        375.0,
        390.0,
        405.0,
        420.0,
        435.0,
        450.0,
        465.0,
        480.0,
        495.0,
        510.0,
        525.0,
        540.0,
        555.0,
        570.0,
        585.0,
        600.0,
        615.0,
        630.0,
        645.0,
        660.0,
        675.0,
        690.0,
        705.0,
        720.0,
        735.0,
        750.0,
        765.0,
        780.0,
        795.0,
        810.0,
        825.0,
        840.0,
        855.0,
        870.0,
        885.0,
        900.0,
        915.0,
        930.0,
        945.0,
        960.0,
        975.0,
        990.0,
        1005.0,
        1020.0,
        1035.0,
        1050.0,
        1065.0,
        1080.0,
        1095.0,
        1110.0,
        1125.0,
        1140.0,
        1155.0,
        1170.0,
        1185.0,
        1200.0
      ]
    },
    "resolved_config_artifact": null,
    "resolved_config_sha256": "209cd3d3aea979c729fa871e4a3285fa26c6b73c16bb04a3b7d94f69e385e877",
    "tool_name": "predict_cell",
    "tool_version": "1.0"
  },
  "dfn_weights_sha256": null,
  "spme": {
    "analysis_id": "66ff8d734f56447ea81d69fd7ec4789a",
    "code_revision": "ca0269f5cc7087f13c15ddf18ab54b101b3eda26",
    "environment_sha256": "b5d8f002532862fb0aed8a38ae02967e0312a8e18f8685522980e14c15c69cfd",
    "executed_at": "2026-12-25T01:20:54.729349Z",
    "input_artifacts": [],
    "input_datasets": [],
    "method_name": "predict_cell",
    "method_version": "1.0",
    "random_seed": null,
    "resolved_config": {
      "cell_calibration": null,
      "current_a": [
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "error_budget_mv": null,
      "fallback": "spme",
      "include_fields": true,
      "initial_soc": 0.4,
      "log_ratios": [
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "max_spread_mv": null,
      "method_version": "1.0",
      "mode": "spme",
      "rest_s": null,
      "rested_voltage_v": null,
      "temperature_c": 25.0,
      "time_s": [
        0.0,
        15.0,
        30.0,
        45.0,
        60.0,
        75.0,
        90.0,
        105.0,
        120.0,
        135.0,
        150.0,
        165.0,
        180.0,
        195.0,
        210.0,
        225.0,
        240.0,
        255.0,
        270.0,
        285.0,
        300.0,
        315.0,
        330.0,
        345.0,
        360.0,
        375.0,
        390.0,
        405.0,
        420.0,
        435.0,
        450.0,
        465.0,
        480.0,
        495.0,
        510.0,
        525.0,
        540.0,
        555.0,
        570.0,
        585.0,
        600.0,
        615.0,
        630.0,
        645.0,
        660.0,
        675.0,
        690.0,
        705.0,
        720.0,
        735.0,
        750.0,
        765.0,
        780.0,
        795.0,
        810.0,
        825.0,
        840.0,
        855.0,
        870.0,
        885.0,
        900.0,
        915.0,
        930.0,
        945.0,
        960.0,
        975.0,
        990.0,
        1005.0,
        1020.0,
        1035.0,
        1050.0,
        1065.0,
        1080.0,
        1095.0,
        1110.0,
        1125.0,
        1140.0,
        1155.0,
        1170.0,
        1185.0,
        1200.0
      ]
    },
    "resolved_config_artifact": null,
    "resolved_config_sha256": "f04b84fcaa28cff5488322d51d5a45285bef40b54fa78a284f581a8b913bed3b",
    "tool_name": "predict_cell",
    "tool_version": "1.0"
  },
  "spme_weights_sha256": null
}
```
