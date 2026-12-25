# Prospective SPMe label acquisition

**Question.** With four initial PyBaMM simulations and budget for four more,
can a neural committee select better training profiles than a uniform random
draw? The predefined pilot requires lower pooled terminal voltage **and**
electrolyte RMSE on a separate holdout. Any failed forecast blocks a win.
This is a synthetic CPU benchmark. It leaves packaged models and defaults unchanged.

## Run

From a source checkout, use a fresh output directory.

```sh
python -m pip install -e '.[ml]'
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.active_sampling /tmp/br-active --budget 4 --diversity 0.5
python -m unittest discover -s tests -p 'test_modeling_active_sampling.py' -v
```

`--budget` sets additional labels per strategy from 1 to 48.
`--diversity 0` selects by disagreement alone and `--diversity 1` by distance
alone. The default uses equal weights. Freeze new test seeds before comparing
further design choices because this test set has now been scored.

## How the next labels are chosen

1. Generate three independent pools with seeds 90210, 90220 and 90230.
   Each has four initial profiles and 48 candidates. The
   [forcing generator](../battery/ml/spme_design.py) cycles between smooth
   random ramps, pulses and offset sinusoids. Each 600 s drive has 121
   charging-positive samples, peak magnitude 1–4.5 A, initial SOC from
   0.40, 0.55 or 0.70 and temperature from 15, 25 or 35 °C. Conditions use
   the pool seed plus one. Duplicate current traces abort the run.
2. Request labels only for the four initial drives. Train three supervised
   [DeepONet salt corrections](nonlinear-spme.md#what-is-learned) with
   initialization seeds 113, 127 and 139. For each candidate, evaluate
   predicted terminal voltages with the nonlinear readout. Disagreement is
   the RMS over time of the population standard deviation in mV.
3. Scale disagreement by the original pool maximum. Measure novelty by distance
   to the nearest initial or previously selected drive. Distance combines RMS
   current difference divided by 4.5 A, SOC difference divided by 0.30 and
   temperature difference divided by 20 °C in a Euclidean norm. At each step,
   divide by the largest remaining distance. A zero maximum contributes zero.
   Pick the highest weighted sum without replacement, breaking ties by row ID.
   Uniform random acquisition uses the pool seed plus two without replacement.
4. Write all plans to `proposals.json` before solving **any** candidates.
   Label only the union of both strategies, reusing overlaps once. Each
   final fit sees only its own eight labels. Refit from scratch with matched
   initialization and minibatch index streams, 300 Adam updates per member,
   width 48, batch size four and the same fixed salt and voltage loss.
5. After all six final committees are frozen, generate a common new test set
   of 36 drives with seed 90240. Compare ensemble means to PyBaMM SPMe at all
   121 times and 60 electrolyte nodes. Voltage uses the full nonlinear readout.
   Pool squared errors equally across profiles and draws before taking the root.
   No fallback, retraining or test-driven model choice occurs.

## Observed results

| Pool seed | Active mV | Random mV | Active mol/m³ | Random mol/m³ |
| --- | ---: | ---: | ---: | ---: |
| 90210 | 0.06746 | 0.06838 | 1.689 | 1.775 |
| 90220 | 0.05348 | 0.16943 | 1.898 | 5.204 |
| 90230 | 0.06272 | 0.16114 | 1.763 | 4.550 |
| Pooled RMSE | 0.06150 | 0.14065 | 1.786 | 4.120 |

Active sampling met both criteria with zero failures. Voltage RMSE fell by
56.3% and electrolyte RMSE by 56.7% relative to matched random acquisition.
The first draw was close, with two shared additions. Across all draws the
benchmark requested 34 distinct training simulations and 36 test simulations.
Nine initial and 18 final network fits used 8,100 Adam updates in total.
The full run took about 21 seconds locally on one CPU thread.

**Limits.** This compares equal label budgets. Active selection requires extra
committee training and candidate inference. The 36 test profiles are shared
across draws. Three acquisition draws and one waveform generator provide
limited evidence for generalization. This experiment cannot isolate the value
of disagreement from diversity or establish benefits on real cells, unfamiliar
profiles, additional rounds or other budgets.

The [recorded report](evidence/active-sampling.json) includes the acquisition
scores, selected row IDs, input digests, library versions and every held-out
profile error. IDs index the complete pool from zero. Score arrays begin
at row four. [Tests](../tests/test_modeling_active_sampling.py) replay choices,
audit labeling order and verify unit conversions and failure handling.
[Scientific methods](../battery/ml/active_sampling.py) and the
[benchmark](../benchmarks/active_sampling.py) are independently importable.
