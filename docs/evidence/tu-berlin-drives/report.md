# TU Berlin LG M50LT held-out drive voltage

This report overlays measured LG M50LT voltage on the eight held-out TU Berlin
drives against nominal Chen2020 SPMe and the frozen NMC063 dynamic correction.

## What ran

1. **Fetch measured traces.** Verified the TU Berlin 25 °C split archive ranges by SHA-256 and opened only the named CSV members.
2. **Replay frozen calibration.** Loaded the recorded NMC063 coefficients and called predict_holdout on each unseen cell and profile. Measured voltage was not a forecast input.
3. **Score and plot.** Checked the replayed RMSE, bias and peak residual against docs/evidence/drive-cycles.json, then wrote current, voltage and residual figures for every held-out drive.

## Inputs

- doi: `10.14279/depositonce-21133`
- url: `https://api-depositonce.tu-berlin.de/server/api/core/bitstreams/2bfee573-3db8-4701-8faf-3a7251da442b/content`
- license: `CC BY 4.0`
- training_cell: `NMC063`
- held_out_cells:

```json
[
  "NMC068",
  "NMC069"
]
```

- source_sha256:

```json
{
  "NMC068:4_CSHVC": "36d1e02ba29fd4e1e00005d25bbdaf0ef34562183ba9feb6bd005a4f654902c6",
  "NMC068:5_FTP-72": "566174b16ec5efbf451938195734d336f5ca95e5e6d82c681951799f47a6c12a",
  "NMC068:6_FTP-75": "927d88da763b97f64e3d52eafcb1edc0ba8f2b21c6a54ad2a5889319024c441d",
  "NMC068:7_HWFET": "ac1f51e79af57102bca61ea8f3752cebb4c4a6226e249d5bce3fcc226cd246b4",
  "NMC069:9_US06": "a2f6afb3bf8fc52f6e233d0b5adf7bb2ca7e3fcd0b680340cc74c364ec3c93d0",
  "NMC069:10_PDTCB": "af8ded432ffcf5fa9296e52ad7706ced01c5a5ad7c6a954d4951a0fe2b851227",
  "NMC069:11_PDMHC": "4aa9ee8fa17c177085e20256f92d906b978b2baed52b41e2da9a0761127723f7",
  "NMC069:12_OCTBC": "08eb3b2945c08669d4aa1950c69ba0b47d1b5869ce532930d3513573d8c76134"
}
```


## Method settings

```json
{
  "parameter_set": "Chen2020",
  "initial_soc": 0.999999,
  "ambient_c": 25,
  "horizon_s": 300,
  "current_convention": "charging_positive",
  "residual_definition": "1000 * (V_prediction - V_measured)",
  "allow_peak_extrapolation": true,
  "fitted_method_version": "1.0"
}
```

## Diagnostics and fallbacks

- NMC068 HWFET peak current exceeds the training maximum of 7.7754 A. The plot uses the recorded diagnostic path that ordinary holdout prediction refuses.
- NMC069 US06 peak current exceeds the training maximum of 7.7754 A. The plot uses the recorded diagnostic path that ordinary holdout prediction refuses.
- No fallback. Every held-out simulation completed on the requested path.

## Results

Held-out RMSE in mV on the 3,300 native knots:

- NMC068 CSHVC: SPMe 10.9447 mV, dynamic 13.3019 mV, dynamic bias -8.0384 mV, peak 60.2645 mV, Worse than SPMe.
- NMC068 FTP-72: SPMe 11.5124 mV, dynamic 14.2601 mV, dynamic bias -9.3782 mV, peak 58.7322 mV, Worse than SPMe.
- NMC068 FTP-75: SPMe 15.5344 mV, dynamic 6.9944 mV, dynamic bias -2.4819 mV, peak 131.5058 mV, Pass.
- NMC068 HWFET: SPMe 11.1137 mV, dynamic 5.5147 mV, dynamic bias -2.6903 mV, peak 37.2626 mV, Above peak.
- NMC069 US06: SPMe 11.4217 mV, dynamic 6.0018 mV, dynamic bias -4.0352 mV, peak 44.7379 mV, Above peak.
- NMC069 PDTCB: SPMe 10.2553 mV, dynamic 4.6274 mV, dynamic bias -3.581 mV, peak 12.3351 mV, Pass.
- NMC069 PDMHC: SPMe 19.5356 mV, dynamic 1.2996 mV, dynamic bias -0.3417 mV, peak 6.999 mV, Pass.
- NMC069 OCTBC: SPMe 18.9279 mV, dynamic 5.7963 mV, dynamic bias -1.7895 mV, peak 22.2067 mV, Pass.

All-profile gate: missed.

## Figures

### NMC068 CSHVC current

![NMC068 CSHVC current](fig01-current-nmc068-cshvc.svg)

Figure 1. Measured charging-positive current in A versus time in s for NMC068 CSHVC.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC068 CSHVC voltage

![NMC068 CSHVC voltage](fig02-voltage-nmc068-cshvc.svg)

Figure 2. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC068 CSHVC. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC068 CSHVC residual

![NMC068 CSHVC residual](fig03-residual-nmc068-cshvc.svg)

Figure 3. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC068 CSHVC. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

### NMC068 FTP-72 current

![NMC068 FTP-72 current](fig04-current-nmc068-ftp-72.svg)

Figure 4. Measured charging-positive current in A versus time in s for NMC068 FTP-72.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC068 FTP-72 voltage

![NMC068 FTP-72 voltage](fig05-voltage-nmc068-ftp-72.svg)

Figure 5. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC068 FTP-72. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC068 FTP-72 residual

![NMC068 FTP-72 residual](fig06-residual-nmc068-ftp-72.svg)

Figure 6. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC068 FTP-72. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

### NMC068 FTP-75 current

![NMC068 FTP-75 current](fig07-current-nmc068-ftp-75.svg)

Figure 7. Measured charging-positive current in A versus time in s for NMC068 FTP-75.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC068 FTP-75 voltage

![NMC068 FTP-75 voltage](fig08-voltage-nmc068-ftp-75.svg)

Figure 8. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC068 FTP-75. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC068 FTP-75 residual

![NMC068 FTP-75 residual](fig09-residual-nmc068-ftp-75.svg)

Figure 9. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC068 FTP-75. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

### NMC068 HWFET current

![NMC068 HWFET current](fig10-current-nmc068-hwfet.svg)

Figure 10. Measured charging-positive current in A versus time in s for NMC068 HWFET.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC068 HWFET voltage

![NMC068 HWFET voltage](fig11-voltage-nmc068-hwfet.svg)

Figure 11. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC068 HWFET. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC068 HWFET residual

![NMC068 HWFET residual](fig12-residual-nmc068-hwfet.svg)

Figure 12. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC068 HWFET. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

### NMC069 US06 current

![NMC069 US06 current](fig13-current-nmc069-us06.svg)

Figure 13. Measured charging-positive current in A versus time in s for NMC069 US06.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC069 US06 voltage

![NMC069 US06 voltage](fig14-voltage-nmc069-us06.svg)

Figure 14. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC069 US06. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC069 US06 residual

![NMC069 US06 residual](fig15-residual-nmc069-us06.svg)

Figure 15. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC069 US06. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

### NMC069 PDTCB current

![NMC069 PDTCB current](fig16-current-nmc069-pdtcb.svg)

Figure 16. Measured charging-positive current in A versus time in s for NMC069 PDTCB.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC069 PDTCB voltage

![NMC069 PDTCB voltage](fig17-voltage-nmc069-pdtcb.svg)

Figure 17. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC069 PDTCB. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC069 PDTCB residual

![NMC069 PDTCB residual](fig18-residual-nmc069-pdtcb.svg)

Figure 18. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC069 PDTCB. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

### NMC069 PDMHC current

![NMC069 PDMHC current](fig19-current-nmc069-pdmhc.svg)

Figure 19. Measured charging-positive current in A versus time in s for NMC069 PDMHC.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC069 PDMHC voltage

![NMC069 PDMHC voltage](fig20-voltage-nmc069-pdmhc.svg)

Figure 20. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC069 PDMHC. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC069 PDMHC residual

![NMC069 PDMHC residual](fig21-residual-nmc069-pdmhc.svg)

Figure 21. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC069 PDMHC. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

### NMC069 OCTBC current

![NMC069 OCTBC current](fig22-current-nmc069-octbc.svg)

Figure 22. Measured charging-positive current in A versus time in s for NMC069 OCTBC.

Applicability: Held-out 300 s idle and discharge window at native timestamps.

### NMC069 OCTBC voltage

![NMC069 OCTBC voltage](fig23-voltage-nmc069-octbc.svg)

Figure 23. Measured, nominal SPMe and dynamic voltage in V versus time in s for NMC069 OCTBC. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Held-out voltage is used only to score and plot. Prediction uses current and the frozen NMC063 coefficients.

### NMC069 OCTBC residual

![NMC069 OCTBC residual](fig24-residual-nmc069-octbc.svg)

Figure 24. Voltage residual in mV, defined as 1000 × (V_prediction − V_measured), versus time in s for NMC069 OCTBC. Nominal SPMe is dashed and the dynamic correction is dotted.

Applicability: Positive residual means the prediction sits above the measurement.

## Applicability

- The chemistry is LG M50LT at 25 °C on 300 s idle and discharge windows.
- The learned correction was fit on NMC063 and frozen before the holdout cells.
- HWFET and US06 are plotted as recorded diagnostics above the training peak current.

## Exclusions

- Training drives on NMC063 are not plotted.
- Offset-only and static fits are scored in the source evidence and omitted from the overlays.
- No raw measurement files are distributed with this snapshot.
- The generated mobile reader is not committed.

## Provenance

```json
{
  "evidence": "docs/evidence/drive-cycles.json",
  "method_sha256": "f2bcafa6322ebbd267fcfb215eb1f53c9b520c71f71735ae358cc76de35f58eb",
  "code_revision": "fc7472751461df23e396ba9ba4e205556079d482",
  "dataset_doi": "10.14279/depositonce-21133"
}
```
