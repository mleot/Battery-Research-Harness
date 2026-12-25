# Chen2020 SPMe prediction versus DFN reference

This report records one synthetic Chen2020 SPMe voltage prediction on the packaged rest / −1 A / rest recipe, compared with a DFN solve of the same recipe.

## Review

Open the phone-preview JPEG figures in this package, read each caption and units,
and check the recorded scores. Review is inspection of those files.

## What ran

1. **Load recipe.** Used the Chen2020 current at 40% initial SOC and 25 °C. It ramps to −1 A at 15 s, holds through 900 s and returns to zero at 915 s.
2. **Predict with SPMe.** Called predict_cell with mode=spme, include_fields=true, and nominal Chen2020 parameters. Physics is the serving default.
3. **Solve DFN reference.** Called predict_cell with mode=dfn on the same recipe so voltage and concentration figures have a higher-fidelity model reference.
4. **Score and plot.** Computed SPMe − DFN voltage residuals in mV and wrote the journal figure set from the returned trajectories.

## Inputs and recipe

- Recipe: `prediction` revision 1 from examples/prediction.json.
- Samples: 81 over 1200 s.
- Current convention: charging_positive.
- Catalog dataset: none. The run used an explicit synthetic Chen2020 recipe.
- Code revision: `2102a912a4f6e9f469c3238ffad064deadf5536b`.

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

![Applied current protocol](fig01-protocol-current.jpg)

Figure 1. Charging-positive current in A versus time in s for the Chen2020 rest, −1 A discharge and rest recipe. No samples were excluded.

Units: s, A.

Applicability: Synthetic explicit current recipe. Current is charging-positive.

### Terminal voltage overlay

![Terminal voltage overlay](fig02-voltage-overlay.jpg)

Figure 2. SPMe prediction and DFN reference terminal voltage in V versus time in s on the shared 81-point grid. DFN is a model reference, not a measurement.

Units: s, V.

Applicability: Chen2020 physics at 25 °C and 40% initial SOC. No measured voltage is plotted.

### Voltage residual versus time

![Voltage residual versus time](fig03-voltage-residual.jpg)

Figure 3. Voltage residual in mV, defined as 1000 × (V_SPMe − V_DFN), versus time in s. Positive residual means SPMe voltage is higher than DFN.

Units: s, mV.

Applicability: Residuals use the shared prediction grid. DFN is the higher-fidelity reference.

### Residual distribution

![Residual distribution](fig04-residual-histogram.jpg)

Figure 4. Histogram of the 81 voltage residuals in mV. The vertical axis is sample count on the prediction grid.

Units: mV, count.

Applicability: All 81 grid samples are included. This is not a measured-error distribution.

### Concentration at the last full-load knot

![Concentration at the last full-load knot](fig05-concentration-end-discharge.jpg)

Figure 5. Through-thickness concentration in mol/m³ versus through-cell position x in µm at the last −1 A knot (900 s). The ramp to zero ends at 915 s. The first two panels show particle surface concentrations. Vertical lines mark the boundaries between the anode, separator and cathode.

Units: µm, mol/m³.

Applicability: SPMe particle-surface fields are through-thickness averages and appear flat. DFN resolves an electrode-thickness gradient.

![fig05a-anode-particle.jpg](fig05a-anode-particle.jpg)

![fig05b-cathode-particle.jpg](fig05b-cathode-particle.jpg)

![fig05c-electrolyte.jpg](fig05c-electrolyte.jpg)

### Region-mean concentration versus time

![Region-mean concentration versus time](fig06-concentration-region-means.jpg)

Figure 6. Mean concentration in mol/m³ versus time in s across 20 cell centers per region. Both models use solid lines for anode particle surfaces and dashed lines for cathode particle surfaces. Black denotes SPMe and red denotes DFN. In the electrolyte panel, solid, dashed and dotted traces identify the anode, separator and cathode, respectively.

Units: s, mol/m³.

Applicability: Means hide through-thickness structure that Figure 5 shows at one time.

![fig06a-anode-particle-mean.jpg](fig06a-anode-particle-mean.jpg)

![fig06b-cathode-particle-mean.jpg](fig06b-cathode-particle-mean.jpg)

![fig06c-electrolyte-means.jpg](fig06c-electrolyte-means.jpg)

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
    "analysis_id": "7d9fea0dc7f64d67bed5600b06b2859b",
    "code_revision": "2102a912a4f6e9f469c3238ffad064deadf5536b",
    "environment_sha256": "b5d8f002532862fb0aed8a38ae02967e0312a8e18f8685522980e14c15c69cfd",
    "executed_at": "2026-12-25T01:22:06.819712Z",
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
    "analysis_id": "2e2865e89fc647329304cbf5c682bd11",
    "code_revision": "2102a912a4f6e9f469c3238ffad064deadf5536b",
    "environment_sha256": "b5d8f002532862fb0aed8a38ae02967e0312a8e18f8685522980e14c15c69cfd",
    "executed_at": "2026-12-25T01:22:06.428274Z",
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
