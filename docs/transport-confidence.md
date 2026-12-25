# Calibrated transport prediction v1

Use this opt-in SDK for nominal Chen2020 SPMe simulations. The same profile
works through the [CLI, HTTP and MCP adapters](guarded-predictions.md). Existing `predict_cell`
modes, default physics and the original 24-drive guard are unchanged. The new
policy selects one of three frozen electrolyte-transport ensembles using
validation errors, then screens predictions using a separate calibration set.

```python
from battery.tools.transport_confidence import ConfidenceRequest, predict_confident

request = ConfidenceRequest(
    time_s=(0, 5, 100, 105, 300, 305, 400, 405, 600),
    current_a=(0, -1.5, -1.5, 0, 0, 1.5, 1.5, 0, 0),
    initial_soc=0.55,
    temperature_c=25,
    objective="balanced",
    include_fields=True,
)
result = predict_confident(request)
print(result.status, result.selected, result.diagnostics)
if result.prediction:
    p = result.prediction
    print(p.used, p.uncertainty, p.fallback_reasons, p.voltage_v)
```

The accepted example has 0.000619 mV RMS ensemble spread and a 0.008635 mV
voltage error indicator. Set `error_budget_mv=0.005` to trigger a whole-drive
SPMe restart, or choose `fallback="dfn"` for DFN. The SDK returns `partial`
with the fallback reason and all outputs from that solver. A failed solver
returns `not_applicable` without a prediction. Uncertainty, when present,
always describes the neural candidate. Missing or corrupt policy or weight
assets trigger physics. No reference labels are collected during learned inference.

## What enters the model

The three members predict electrolyte concentration corrections to linearized
transport from current history. The SPMe operator computes terminal voltage
using the solid state and each member’s electrolyte prediction. The SDK returns
ensemble averages at the requested knots, optionally including the five
concentration fields in mol/m³. Spread is the square root of the time average
of population voltage variance across members, converted from V to mV.

The calibrated route screens the following properties before inference.

- Knots must span 0 to 600 s and align with the 5 s grid. All 121 points count
  for the current checks and voltage disagreement even with sparse output.
- Current is charging-positive and linearly interpolated. Its absolute peak
  must be 1–4 A and its arithmetic sample mean within ±1 µA of zero. This
  follows the synthetic generator. A zero sample mean does **not** imply zero
  charge transfer because trapezoidal integration gives the endpoints half weight.
- Initial SOC must be 0.40, 0.55 or 0.70 and temperature 15, 25 or 35 °C.
  Other values inside the original continuous operating range also go to physics.

These checks catch some distribution shifts. They cannot establish that an
arbitrary waveform was drawn from the calibration population.

## Selection and calibration

The [CPU benchmark](../benchmarks/transport_confidence.py) uses independent
seeds and rejects duplicate current traces. Each validation, calibration and
test draw chooses switching or chirp with equal probability, centers its
samples, scales to a uniform absolute peak from 1 to 4 A and independently
samples SOC and temperature from the grids above. PyBaMM SPMe supplies the
synthetic reference. Each drive contributes 121 voltages and 121 × 60
electrolyte concentrations. All scores are root mean square errors.

| Split | Seed | Drives | Purpose |
| --- | ---: | ---: | --- |
| Validation | 81011 | 32 | Score all packaged ensembles and select per task |
| Calibration | 81012 | 79 | Estimate the voltage indicator and spread cutoff for selected modes only |
| Test | 81013 | 64 | Compare frozen gates on fresh dynamic drives |
| Post-hoc stress | 81014 | 32 | Probe shifted pulses and sweeps at SOC 0.55 and 25 °C with a −1.5 A bias and 3 A amplitude |

| Validation mode | Voltage RMSE (mV) | Electrolyte RMSE (mol/m³) |
| --- | ---: | ---: |
| spme_physics | 0.016161 | 0.271226 |
| spme_data | 0.005630 | 0.169951 |
| spme_hybrid | 0.008522 | 0.187624 |

`voltage` minimizes voltage error with electrolyte error breaking ties.
`electrolyte` swaps that order. `balanced` minimizes the Euclidean norm of
the two errors divided by 0.1 mV and 3 mol/m³ respectively. These are
research weighting choices. All three picked `spme_data` before calibration.
The policy and weights are SHA-256 pinned. The benchmark writes the frozen
policy before generating the test split.

For each calibration drive, subtract RMS spread from voltage RMSE. Following
[split conformal calibration](https://arxiv.org/abs/2107.07511), take the
one-based rank ceil(0.90 × (79 + 1)) = 72 of those scores, floored at zero.
The resulting indicator equals spread plus 0.008016 mV. Reject predictions
above the requested indicator budget (default 0.15 mV), or spread above the
empirical 90th percentile using the higher sample (0.003069 mV).
`max_spread_mv` can tighten this limit. The budget is a filter on the indicator.
Actual errors can exceed it.

**The 90% target applies marginally to whole-drive voltage RMSE before
filtering, assuming exchangeable calibration and future drives.** It makes no
claim about conditional coverage on accepted drives, individual time points,
salt error, other drive distributions, measured cells or physics outputs.
This also applies when the task is `electrolyte`.

## Held-out results and limitations

[Full evidence](evidence/transport-confidence.json) includes per-drive scores,
input hashes, split seeds, family breakdowns and replayable gates. The baseline
applies the original guard to the same selected ensemble. Adding the default
budget to that baseline left decisions unchanged. Accepted RMSE pools only
the drives accepted by each row.

| Drives and guard | Accepted | Indicator covers raw error | Misses among accepted | Accepted RMSE (mV) | Accepted above 0.15 mV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test, original | 44/64 | 56/64 | 1/44 | 0.004146 | 0 |
| Test, calibrated | 60/64 | 56/64 | 5/60 | 0.005984 | 0 |
| Test, calibrated with support checks | 60/64 | 56/64 | 5/60 | 0.005984 | 0 |
| Stress, original | 0/32 | 0/32 | — | — | 0 |
| Stress, calibrated | 16/32 | 0/32 | 16/16 | 0.018258 | 0 |
| Stress, calibrated with support checks | 0/32 | 0/32 | — | — | 0 |

Observed marginal coverage was **87.5%**, below the nominal target.
Accepting 16 extra test profiles increased error on the accepted set.
All five accepted misses were switching drives. One raw stress drive exceeded
the budget. The calibrated gate alone accepted 16 shifted drives and
underestimated every one. **Decision** After seeing this failure, we added
the support checks above. All 32 stress drives triggered physics on replay.
This replay describes a post-hoc fix. Evaluating robustness requires fresh
shifted profiles. Model choice and calibration coefficients stayed frozen.

## Reproduce

From a source checkout, pass a new output directory to avoid overwriting a run.

```sh
python -m pip install -e '.[simulation]'
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.transport_confidence /tmp/br-transport-reproduction
python -m unittest discover -s tests -p 'test_modeling_transport_confidence.py' -v
```

The benchmark writes `transport-confidence.json` and `report.json` locally.
It leaves the packaged policy untouched. The recorded CPU run used PyBaMM
26.12.0.0 and NumPy 2.5.5. Expect small numerical differences across platforms.
