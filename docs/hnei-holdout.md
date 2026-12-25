# Can a model predict discharge voltage on a new cell?

[Open the illustrated results](evidence/hnei-holdout/README.md) for the cell split, scores and limits. This offline CPU benchmark changes no served model. It evaluates a blind population prediction for a known constant-current protocol.

## Record and attribution

Use the [Hawaiʻi Natural Energy Institute experiment by Devie, Baure and Dubarry](https://doi.org/10.3390/en11051031) through [Battery Archive](https://batteryarchive.org/) and Tan, Hong et al., [BatteryLife processed v10](https://doi.org/10.5281/zenodo.18646655) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). See the [BatteryLife benchmark](https://github.com/Ruifeng-Tan/BatteryLife) and its [processing logic](https://github.com/Ruifeng-Tan/BatteryLife/blob/main/process_scripts/preprocess_HNEI.py). The packet extracts, resamples and compares voltage windows. The source ZIP stays local.

Each of the 14 IDs has prefix `HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_`. They share nominal chemistry, format and cycling conditions. The publisher's processing can impute cycles within a cell. Its cycle numbers differ from raw ones. We reject repeated voltage vectors among the sampled windows. This does not recover a complete raw data lineage. We use recorded signed current for screening and a common prescribed load for prediction. Cell identity, voltage, discharge counters, cycle duration, measured temperature and eventual capacity never enter the network.

## Repeat locally

Install the ML extra. Download the release once. The runner requires the exact ZIP digest before reading any members and disallows class loading. Choose an unused output directory.

```sh
python -m pip install -e '.[ml]'
D=examples/generated/related
mkdir -p "$D"
curl -fL https://zenodo.org/records/18646655/files/HNEI.zip -o "$D/HNEI.zip"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.hnei_holdout "$D/HNEI.zip" "$D/run"
# Optional static figures
python -m pip install matplotlib pillow
MPLBACKEND=Agg python -m benchmarks.hnei_figures "$D/run"
```

The training CLI writes numeric weights, frozen pre-test predictions and a report. To replay the committed weights and recompute scores offline with the ML extra, run `python -m unittest discover -s tests -p 'test_modeling_cell_holdout.py'`. The test allows 2 µV numerical drift for the saved ensemble predictions.

## What the network sees

Time starts at the first sample below −0.1 A. Require a complete window with strictly increasing timestamps, gaps at most 13 s, current within 0.05 A of −4.2 A and voltage within 2.9–4.3 V. The report uses zero-based half-open source intervals including the right interpolation bracket. Any invalid window stops the benchmark. No test drive can disappear from the denominator.

At cycle n and time t in seconds the three features are normalized age a = (n − 1)/350, discharged charge q = 4.2t/3600 Ah, and polarization p = 1 − exp(−t/60). Fit a first-order approximation to the loaded response by nonnegative least squares on training means.

    V_circuit = b₀ − b₁a − b₂q − b₃p − b₄aq − b₅ap

This uses a fixed relaxation time and a local linear charge slope. The fitted intercept includes the initial load step. A single current cannot identify resistance and capacitance separately. This is a phenomenological circuit prior for these cells. No Chen2020 chemistry or simulated SPMe labels are assumed.

The neural regressor has two tanh layers of width 24 and a scalar output scaled by 0.25 V and shifted by 3.75 V. Each update sees all training windows. The voltage loss averages squared measurement errors scaled by 50 mV. The circuit loss averages squared discrepancies between predicted and circuit voltage increments over 20 s, scaled by 10 mV. It also evaluates unlabeled intermediate ages every 25 cycles. Both losses use unit starting weights for the [six hybrid policies](training-lab.md). The data control sets the circuit weight to zero while retaining the same features and initialization. The mean baseline averages training voltages pointwise at the matching cycle and second.

Only validation scores choose the hybrid. Every test cell receives the same frozen voltage curve for a given age. A simpler training mean is a strong reference because both ages and loads repeat. Extending this to additional protocols or a short cell-specific calibration would require a new test cohort.
