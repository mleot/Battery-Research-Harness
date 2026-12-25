# Learning potential profiles from DFN simulations

## Pilot design

With the Chen2020 model at 55% initial SOC and 25 °C, test whether a learned
SPMe correction improves predictions of DFN electrolyte potential and local
reaction overpotentials. Compare against uncorrected SPMe and ordinary least
squares on the same seven causal features. Report pooled and per-family errors
for all three methods and all four outputs in mV. Treat a neural advantage as
exploratory only if the three-seed mean beats **both** controls on pooled RMSE
for all four outputs. Report every profile and identify regressions by family.
The study does not make a parameter recovery or deployment decision.

Train on 12 random ramps and 12 biased sinusoids with seed 829003. Reserve 4
independent ramps, 4 alternating-sign staircases and 4 frequency sweeps with
seed 829004. Use 61 samples at 10 s spacing over 600 s. Freeze all 600 full-batch
optimizer steps for each of seeds 413, 417 and 419 before evaluating the holdout.
No split, model or optimizer setting is selected by test error.

## What the experiment measures

The [joint DFN study](joint-dfn.md) predicted concentrations and terminal voltage.
Here the [operator](../battery/ml/dfn_operator.py) learns local potential errors,
including the reaction overpotential η that drives interfacial kinetics. The
[benchmark](../benchmarks/dfn_operator.py) solves both models with PyBaMM
26.12.0.0 and IDAKLU, relative tolerance 10⁻⁸, absolute tolerance 10⁻⁹ and
initial step 10⁻⁷ s. Each profile starts from a rested cell at 0 A. Current is
charging-positive, ranges from −2 to 2 A and varies linearly between knots.

Each row has 101 values in mV. In through-thickness order from the negative
collector toward the positive collector, columns 0–59 are electrolyte potential
relative to the negative collector. Each electrode and the separator has 20
finite volumes. Columns 60–79 and 80–99 are local negative and positive reaction
overpotentials. Column 100 is terminal voltage. The extractor checks terminal
voltage against the collector potential difference and verifies the DFN identity
η = φₛ − φₑ − U at every electrode volume to 10⁻⁷ V. SPMe has reduced kinetics
so the same local identity is not imposed on its reaction outputs.

Only the applied current history feeds the neural branch. Its seven inputs are
the present current, integrated charge divided by 600 s and five exponentially
filtered currents with time constants 5, 20, 60, 180 and 600 s. All are divided
by 2 A. Integration uses only the current interval and earlier samples. A
32-unit SiLU layer predicts 12 coefficients of a learned 101-position grid
basis. The bias-free operator has 1,820 parameters per seed and zero correction
at uninterrupted rest. Ordinary least squares uses the same inputs and has
no intercept. Both corrections are added to the corresponding SPMe fields.

Targets are DFN minus SPMe. The neural loss equally averages the four group
mean-square errors after dividing each group's residual by its training RMS
scale. Each grid point in a group receives equal weight, regardless of physical
thickness. Adam starts at 0.01 and multiplies its learning rate by 0.4 after
each third of training. The evaluation averages three neural corrections before
computing RMSE over held-out profiles, times and positions. The input, output
and reference archives contain no measured cell data.

## Results

**The all-four criterion was missed.** The ensemble reduced RMSE relative to
SPMe on every output for all 12 drives. Linear regression beat the ensemble on
positive-electrode reaction overpotential for eight drives, including all four
chirps. In the chirp family the linear model also had a lower terminal voltage
RMSE, 0.04244 mV versus 0.04568 mV. Keep the linear comparator in further studies.

| Pooled RMSE (mV) | SPMe | SPMe + linear | SPMe + neural | Neural wins over linear |
| --- | ---: | ---: | ---: | ---: |
| Electrolyte potential | 0.29349 | 0.07844 | 0.03492 | 11 of 12 |
| Negative η | 1.79396 | 0.33524 | 0.13367 | 12 of 12 |
| Positive η | 0.19067 | 0.01062 | 0.01359 | 4 of 12 |
| Terminal voltage | 0.35916 | 0.08073 | 0.04208 | 9 of 12 |

[Recorded evidence](evidence/dfn-operator.json) includes paired scores by
drive, source and artifact hashes, normalization, timing and seeds. The CPU
pilot took 20.66 s overall, with 1.28 s in fitting. This small fixed-grid
study does not establish transfer to different parameters, SOC, temperature
or measured cells. The output heads share a learned basis but do not enforce
local kinetics or charge conservation on predictions. Terminal voltage is
predicted separately from the spatial potentials. The corrections never enter
the PyBaMM equations. There is no fallback, uncertainty calibration or inverse
fit. The installed prediction defaults remain unchanged.

## Reproduce and inspect

Install `.[ml]` and choose a fresh directory. The study runs locally.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=examples/generated/dfn-spatial
python -m benchmarks.dfn_operator "$out"
python -m benchmarks.dfn_inspect "$out"
```

Open `index.html` in that directory. Choose a held-out profile and move the
time slider to see the potential fields across the electrodes and separator.
Switch between absolute values and errors against DFN. The inspector verifies
archive digests, replays the numeric weights and checks every paired RMSE.
The [regression tests](../tests/test_modeling_dfn_operator.py) check units,
potential reference, charge polarity, grid shape, held-out splits and causality.

For a new drive on the same 10 s grid, load the locally generated model and
supply current in amperes. Each prediction requires one SPMe solve.

```python
import json
from pathlib import Path

import numpy as np

from battery.ml.dfn_operator import Design, restore
from benchmarks.state_fit import digest

root = Path("examples/generated/dfn-spatial")
weights = root / "weights.npz"
report = json.loads((root / "report.json").read_text())
if digest(weights) != report["artifacts"]["weights.npz"]:
    raise ValueError("unexpected model archive")
with np.load(weights, allow_pickle=False) as archive:
    operator = restore(Design(), dict(archive))
profile_mv = operator.predict_mv(np.array([0., 1., 1., 0., -1.]))
print(profile_mv[:, 100] / 1000)  # terminal voltage in volts
```
