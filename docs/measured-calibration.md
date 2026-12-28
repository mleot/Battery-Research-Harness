# Independent LG M50 calibration study

## Design fixed before scoring

Use the three raw Maccor files from [Chen et al., Zenodo 4032561](https://zenodo.org/records/4032561).
Fit only cell 02 using its 0.5 A and 2.5 A discharges (steps 7 and 12).
Treat cells 03 and 04 as independent of this calibration. The underlying
Chen2020 parameter set and these records come from the same study.
Never estimate capacity, resistance, or voltage offsets from a validation
discharge. The only initialization measurements on a new cell are its
preceding two-hour rest endpoint and starting chamber temperature.

Report voltage error at native timestamps between 0.5 and 4.0 Ah withdrawn,
a fixed interior region chosen to avoid endpoint and cutoff dependence.
Use the same observed current history from the start of discharge for all
comparisons. Compare nominal SPMe, a constant offset estimated on cell 02,
capacity and initial state adjustment alone, addition of an SOC-dependent
quasi-OCV adjustment, and the full model including effective resistance.
Score 0.5 and 2.5 A separately from 5 and 7.5 A extrapolation. Report
every failure and every row. A transfer claim requires lower RMSE than
both nominal SPMe and the fixed offset on each independent cell at both
calibration rates. Keep explicit extrapolation opt-in.

## Results

All four in-range comparisons passed the specified test. Most of the voltage
improvement came from changing the voltage curve. The effective resistance
correction mattered especially at 2.5 A. These are **voltage errors on two
other cells**. The experiment did not measure their internal concentrations.

Voltage RMSE in mV on the original observation timestamps

| Cell | Discharge | Samples | Nominal | Constant offset | Capacity + SOC | Add quasi-OCV | Add resistance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 03 | 0.5 A | 840 | 57.09 | 13.48 | 56.75 | 2.86 | 0.42 |
| 04 | 0.5 A | 841 | 57.70 | 13.69 | 57.50 | 3.15 | 0.55 |
| 03 | 2.5 A | 168 | 58.81 | 17.07 | 58.57 | 14.11 | 3.18 |
| 04 | 2.5 A | 168 | 58.41 | 16.79 | 58.17 | 13.88 | 3.52 |

Outside the calibration range, also in mV

| Cell | Discharge | Nominal | Constant offset | Full calibration |
| --- | ---: | ---: | ---: | ---: |
| 03 | 5.0 A | 54.52 | 24.05 | 17.54 |
| 04 | 5.0 A | 52.67 | 23.72 | 19.08 |
| 03 | 7.5 A | 39.32 | 32.33 | 40.41 |
| 04 | 7.5 A | 37.45 | 33.32 | 42.20 |

**Decided.** Keep calibration opt-in and reject unsupported rates by default.
The 7.5 A counterexample shows why the linear resistance adjustment cannot
be assumed to work across loads. Extrapolation requires an explicit flag
and produces a warning. The uncalibrated paths retain their original behavior.

**Follow-up check.** Repeated the same fit with [03](evidence/measured-calibration-03.json)
and [04](evidence/measured-calibration-04.json) as the sole training cell in
turn. In each rotation both other cells beat both controls at 0.5 and 2.5 A.
The 12 in-range comparisons reuse three cells and two protocols. They
are not independent replicates. See the [primary report](evidence/measured-calibration.json)
for every error, bias, peak error, resolved SOC and fitted coefficient.
The [transfer voltage figures](lg-m50-transfer.md) overlay those held-out
measurements against the frozen cell 02 prediction.

## Method and limits

1. Restore the Maccor discharge sign from the `Md` column after verifying
   the archived bytes. Validate constant discharge from near full charge
   through the 2.5 V cutoff. Use the existing step-aware capacity integrator
   on the slow discharge. The cell 02 result is 4.997659 Ah. Current is
   positive for charge and negative for discharge throughout the SDK.
2. Use 37 equally spaced SOC points from 10% through 100%. Align both
   discharges by withdrawn ampere-hours divided by slow capacity. At each
   point solve V = E + I R using the two signed currents and observed
   voltages. R is an effective resistance in ohms, including polarization.
   E is a quasi-OCV estimate. Anchor the full-charge endpoint at the mean
   of the two pre-discharge rest voltages, 4.18515 V for cell 02. The
   interior has no relaxed equilibrium measurement.
3. Run Chen2020 SPMe on each training current history with current multiplied
   by 5 Ah divided by fitted capacity, equivalent to changing parallel area.
   Apply the same two-current decomposition to those voltages. Save the
   differences in intercept and resistance. At inference the simulator uses
   capacity-scaled current, while the voltage adjustment uses original
   measured current. The adjustment is ΔE(SOC) + I ΔR(SOC). The constant
   control adds the grid mean of the two training residuals (−55.735 mV)
   to nominal SPMe. The correction changes terminal voltage. Concentration
   fields, when requested, come from the capacity-scaled solve.
4. Supply a known initial SOC or infer it by inverting the monotone
   quasi-OCV curve from a pre-discharge voltage after at least one hour
   at rest. A reading up to 10 mV above the endpoint is capped at 0.999999
   and flagged. Larger mismatches or excursions below the fitted SOC range
   are rejected. All evaluation runs began near full charge. Seven of eight
   primary starts reached the upper cap. Interior SOC inference has only
   been verified on a known synthetic curve.
5. Replay each discharge from its first reading to just beyond 4.01 Ah
   withdrawn using 401 uniform knots and the starting chamber temperature.
   Compare linearly interpolated predictions with each recorded voltage
   between 0.5 and 4 Ah. The frozen model uses no held-out capacity, terminal
   voltage residuals or per-cell offsets. The same full-charge rest reading
   is available to all three calibrated variants. Nominal SPMe starts at
   0.999999. This protocol differs from the [earlier windowed replay](solid-recovery.md).

**Applicability.** The curve is specific to the LG M50 constant-discharge
experiment, near 26.7 °C. Temperature must stay within 2 °C of calibration,
and peak-to-peak current variation must be at most 3% of the mean magnitude.
The rate check allows 2% instrument tolerance. Charging, pulse loads, aged
cells, other temperatures, partial-start SOC accuracy and different cell
designs need separate evidence. This study does not establish a transferable
equilibrium OCV curve, instantaneous DC resistance or learned-model accuracy.

## Use the frozen curve

Install the simulation extra, or add the optional `api` and `mcp` extras.
The numeric cell 02 curve is packaged with the [example](../battery/tools/examples/calibrated.json).
No network or retraining is needed for prediction.

```sh
python -m battery.tools.predict --calibrated-example | python -m battery.tools.predict --request -
```

```python
from battery.tools.cell import describe_predictor, predict_cell, PredictionRequest

example = describe_predictor().calibrated_example
result = predict_cell(example)
print(result.status, result.diagnostics)
if result.prediction:
    print(result.prediction.applied_calibration, result.prediction.voltage_v[-1])

request = PredictionRequest(
    initial_soc=0.7, temperature_c=26.7, current_a=[-1.0] * 81,
    cell_calibration={"curve": example.cell_calibration.curve,
                      "use_capacity": True, "use_ocv": True, "use_resistance": True},
)
```

Use the three switches independently for ablations. The fourth switch,
`allow_rate_extrapolation`, defaults to false. For a rested start replace
`initial_soc` with `rested_voltage_v` and `rest_s`. Select nominal `spme` with
zero log ratios. Other engines and radius fitting reject this correction
because it was fitted against nominal SPMe.

| Operation | Python / MCP | HTTP | CLI |
| --- | --- | --- | --- |
| Discover prediction example | `describe_predictor` | GET `/v1/predictor` | `--calibrated-example` |
| Discover fit inputs | Python `calibration_example()` | POST example in `/docs` | `--calibration-example` |
| Fit | `calibrate_cell` | POST `/v1/calibrations` | `--calibrate FILE` |
| Predict | `predict_cell` | POST `/v1/predictions` | `--request FILE` |
| Score | `replay_cell` | POST `/v1/replays` | `--replay FILE` |

### Try a fit without measurement files

Previously `--calibrated-example` gave a **prediction** using an existing curve.
To create a curve, use the new **fit** example. The synthetic inputs represent
a 5 Ah cell discharged at −0.5 and −2.5 A with samples every 60 seconds.
The example digest covers the canonical JSON of the two synthetic traces.

```sh
python -m battery.tools.predict --calibration-example | python -m battery.tools.predict --calibrate -
```

```python
from battery.tools.cell import calibrate_cell, calibration_example

result = calibrate_cell(calibration_example())
if result.status == "success":
    print(result.curve.capacity_ah)  # 5.0
else:
    print(result.diagnostics)
```

Send the same input JSON to the HTTP route or the modeling-enabled MCP tool.
A positive discharge sample is invalid (CLI exit 2, HTTP 422, MCP tool error).
Halving the slow trace times gives an implausible capacity. Expect
`not_applicable`, a null curve and `calibration_failed` (CLI exit 1,
HTTP 200, MCP structured result). Check status before reusing a curve.
For predictions, `partial` can include a usable fallback. Check diagnostics
and the model actually used.

Fit requests contain `cell_id`, `source_sha256`, `slow`, `fast` and optional
`grid_points`. Each trace contains aligned `time_s` from zero, `current_a`,
`voltage_v`, plus scalar `temperature_c`, `rested_voltage_v` and `rest_s`.
The digest is caller-declared in the SDK. The benchmark verifies each source
file. Pass the returned `curve` under `cell_calibration.curve` in the prediction
or replay profile. See [transport setup](solid-recovery.md#using-the-interfaces).
No request accepts a server filesystem path.

## Reproduce

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
python -m benchmarks.m50_validation examples/generated/calibration-data --download
python -m benchmarks.m50_validation examples/generated/calibration-data --train-cell 03
python -m benchmarks.m50_validation examples/generated/calibration-data --train-cell 04
```

To create the JSON input for the calibration CLI from the same files,
run the following from the repository root.

```sh
python -c 'from pathlib import Path; from benchmarks.m50_data import training; print(training(Path("examples/generated/calibration-data")).model_dump_json())' | python -m battery.tools.predict --calibrate -
```

The [adapter](../benchmarks/m50_data.py) pins SHA-256 values and refuses
changed files. Downloads remain local. The [scientific code](../battery/simulation/calibration.py)
is independent of storage. [Regression tests](../tests/test_modeling_calibration.py)
cover signs, synthetic recovery, operating limits, transport contracts and
the comparison to both controls.

The measured dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Chang-Hui Chen, Ferran Brosa Planella, Kieran O'Regan, Dominika Gastol,
W. Dhammika Widanage and Emma Kendrick published the [experimental validation data](https://doi.org/10.5281/zenodo.4032561).
We converted current polarity, integrated charge, interpolated and fitted
the curves and computed new model comparisons.
