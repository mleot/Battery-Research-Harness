# Learning an LG M50 discharge transient from measurements

A voltage correction learned on cell 02 improved all four rested discharge
starts on cells 03 and 04. It increased errors on every external FZJ window.
Use the correction only as an opt-in experiment for LG M50 starts.
The [measured endpoint](guarded-predictions.md) now serves the frozen cell
02 curve. Existing prediction defaults and physics models are unchanged.

## What the model sees

1. The [Maccor reader](../benchmarks/m50_data.py) verifies the
   [Chen et al. files](https://doi.org/10.5281/zenodo.4032561) by SHA-256,
   converts discharge current to negative amperes and checks complete
   discharges following rest. Time zero is the first loaded sample.
2. The nominal isothermal Chen2020 SPMe predicts terminal voltage from near-full
   charge (SOC 0.999999), initial chamber temperature and the current program.
   The model uses PyBaMM 26.12.0.0 and the repository's default IDAKLU settings.
3. On cell 02 alone, the target is measured voltage minus SPMe voltage in mV.
   Step 7 contributes 41 samples and step 12 contributes 44. Both follow
   two hours of rest. Keep native samples through 1,200 s, with no synthetic
   endpoint when the last sample is earlier.
4. At inference the frozen [residual](../battery/ml/measured_dynamics.py)
   reads current history. Add its prediction in mV divided by 1,000 to SPMe
   voltage in V. The correction leaves concentrations and fluxes unchanged.
   Held-out voltage is used only to score the result.

The learner is ridge regression on instantaneous current and three causal
low-pass currents. Each filtered current `u` starts at zero and follows
`τ du/dt = I − u` for τ of 10, 60 and 300 s. The exact update integrates
linear ramps between knots. Each channel `x` contributes two features
`[x, x |x| / (2.5 A)]` in A. The coefficients are signed voltage corrections
in mΩ. They have no interpretation as independently identified resistances.

Minimize the sum of the two per-trace mean squared errors plus
`0.001 A² × ‖coefficients‖²` by augmented least squares. The matched static
control uses only the two instantaneous features. The [prior calibration](measured-calibration.md)
fits the full discharges on 02 and uses preceding rested voltage for initial SOC.
That comparator receives more information than the dynamic or static fit.

## Independent cell results

Architecture, regularization, split and primary gate were set on 02 before
scoring the two held-out cells. Require at least 10% lower terminal-voltage
RMSE than both nominal physics and the matched static fit **on every row**.
The prior calibration comparison is secondary. All errors below are in mV,
equally weighted per observed sample within a row.

| Cell | Step | Load | Last sample (s) | Samples | SPMe | Static | Prior | Dynamic |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 03 | 7 | C/10 | 1,200 | 41 | 9.380 | 1.509 | 1.398 | 0.535 |
| 03 | 12 | C/2 | 1,181.31 | 44 | 17.766 | 13.001 | 5.310 | 4.308 |
| 04 | 7 | C/10 | 1,200 | 41 | 9.291 | 1.539 | 1.296 | 0.508 |
| 04 | 12 | C/2 | 1,183.38 | 44 | 17.835 | 12.906 | 5.190 | 4.237 |

These cells share the same measurement campaign and protocol. Constant
loads confound time, polarization and withdrawn charge. Validation covers
two cells at about 26.7 °C. It cannot establish the correct internal states,
general drive-cycle behavior, temperature transfer or aging behavior.

## Where transfer failed

Six step-29 discharge and relaxation windows from **one** FZJ INR21700 HPPC
file are reported separately. Each uses 25 °C and infers SOC from its first
voltage via Chen2020. Exclude that sample from scoring. The
[window adapter](../benchmarks/measured_ensemble.py) preserves current edges
on a 15 s grid. Interpolate predictions to 1,202 measured timestamps per
window. No FZJ labels enter the fit. Dynamic RMSE exceeded raw SPMe in all
six windows, rising from 16.145 to 18.856 mV in the first and from 101.646
to 117.577 mV in the last. The [evidence](evidence/measured-dynamics.json)
contains every window, signed bias, peak absolute error, input hashes,
model settings and fitted coefficients. The
[transfer voltage figures](lg-m50-transfer.md) overlay the LG M50 starts
against the frozen residual.

By default `predict` accepts LG M50 starts at SOC 0.999999 after at least
one hour of rest at 25–29 °C. Current must stay within 3% of −0.5 or −2.5 A
with a span at most 3% of mean magnitude. A review added conservative guards
for durations below 60 s and gaps above 60 s. These checks left every
measured result unchanged. These admission criteria extend beyond the few
observed conditions. `allow_extrapolation=True` exposes diagnostic predictions
with explicit reasons outside that scope. All calls retain hard limits of
1,200 s, 3 A magnitude and 20–30 °C.

## Reproduce

Install the simulation extra. Set `FZJ_FILE` to
`FZJ__INR21700__20250606__HPPC__25degC__Digatron.bdf.csv` from the
[Battery Data Alliance release](https://doi.org/10.5281/zenodo.22230066).
Omit `--fzj` for LG only. The download flag fetches missing LG files.

```sh
python -m pip install -e '.[simulation]'
export OMP_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
python -m benchmarks.measured_dynamics examples/generated/calibration-data \
  --download --fzj "$FZJ_FILE" > measured-dynamics.json
python -m unittest discover -s tests -p test_modeling_measured_dynamics.py
```

Reuse the frozen coefficients on a rested LG program without retraining.

```python
import json
from pathlib import Path
from battery.domain.protocol import ProtocolProgram
from battery.ml.measured_dynamics import Drive, DynamicsCurve, predict

report = json.loads(Path("docs/evidence/measured-dynamics.json").read_text())
curve = DynamicsCurve.model_validate(report["curve"])
drive = Drive(
    family="LG_M50", initial_soc=0.999999, preceding_rest_s=7200, temperature_c=26.7,
    program=ProtocolProgram(protocol_id="rested-C10", revision=1,
                            time_s=tuple(range(0, 1201, 30)), current_a=(-0.5,) * 41),
)
voltage = predict(curve, drive)
print(voltage.spme_v[-1], voltage.dynamic_v[-1])
```
