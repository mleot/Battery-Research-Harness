# Chen2020 SPMe prediction versus DFN

Inspection packet for one synthetic Chen2020 SPMe voltage prediction on the packaged rest / −1 A / rest recipe, compared with a DFN solve of the same recipe.

DFN is a model reference, not a laboratory measurement.

## Review this packet

Review means opening the phone-preview JPEG figures below, reading each caption and units, and checking the recorded scores.

Open every JPEG. Then check the scores against [report.md](report.md).

Figure files to open:

- `fig01-protocol-current.jpg`
- `fig02-voltage-overlay.jpg`
- `fig03-voltage-residual.jpg`
- `fig04-residual-histogram.jpg`
- `fig05-concentration-end-discharge.jpg`
- `fig05a-anode-particle.jpg`
- `fig05b-cathode-particle.jpg`
- `fig05c-electrolyte.jpg`
- `fig06-concentration-region-means.jpg`
- `fig06a-anode-particle-mean.jpg`
- `fig06b-cathode-particle-mean.jpg`
- `fig06c-electrolyte-means.jpg`

Score files to open:

- [README.md](README.md)
- [report.md](report.md)
- [report.json](report.json)

## Scores

- Voltage RMSE: **0.2816 mV**
- Voltage bias: **−0.1942 mV**
- Peak absolute residual: **0.3997 mV**
- End voltage, SPMe / DFN: **3.627572 V / 3.627426 V**

Positive residual means SPMe voltage is higher than DFN. Residual is `1000 × (V_SPMe − V_DFN)` in mV.

## Figures

Black is SPMe. Red is DFN, except Figure 1, which is the applied current. Concentration plots use through-cell position `x [µm]`. Vertical lines mark the anode, separator, and cathode.

### Figure 1. Applied current protocol

![Applied current protocol](fig01-protocol-current.jpg)

Charging-positive current in A versus time in s.

### Figure 2. Terminal voltage overlay

![Terminal voltage overlay](fig02-voltage-overlay.jpg)

SPMe prediction and DFN reference terminal voltage in V versus time in s. DFN is a model reference, not a measurement.

### Figure 3. Voltage residual versus time

![Voltage residual versus time](fig03-voltage-residual.jpg)

Voltage residual in mV, defined as `1000 × (V_SPMe − V_DFN)`, versus time in s.

### Figure 4. Residual distribution

![Residual distribution](fig04-residual-histogram.jpg)

Histogram of the 81 voltage residuals in mV.

### Figure 5. Concentration at 900 s

Anode and cathode particle panels share one y-axis scale covering both electrodes. Electrolyte keeps its own scale.

![Figure 5 overview](fig05-concentration-end-discharge.jpg)

![Anode particle surface](fig05a-anode-particle.jpg)

![Cathode particle surface](fig05b-cathode-particle.jpg)

![Electrolyte](fig05c-electrolyte.jpg)

### Figure 6. Region-mean concentration versus time

![Figure 6 overview](fig06-concentration-region-means.jpg)

![Anode particle mean](fig06a-anode-particle-mean.jpg)

![Cathode particle mean](fig06b-cathode-particle-mean.jpg)

![Electrolyte means](fig06c-electrolyte-means.jpg)

## Full record

- Source report: [report.md](report.md)
- Machine record, including trajectories: [report.json](report.json)
- Figure rules: [figure guidance](../../figure-guidance.md)
