# Do sensitivity and voltage gradients agree?

The [anchored residual experiment](physics-learning.md) fits the part of SPMe
voltage left over after a nominal value and a first-order parameter expansion.
Each recipe needs its own nominal SPMe solve. The model receives all 81 current
samples, so it is intended for a known protocol. The four inputs q are natural
log ratios of diffusivities and particle radii to their Chen2020 references.
The network predicts a residual in mV and automatic differentiation gives its
Jacobian in mV per unit log ratio.

Two different derivatives matter. The physical Jacobian describes how predicted
voltage changes when a **battery parameter** changes. The diagnostic compares
the gradients of voltage error and Jacobian error with respect to the **network
weights**. A negative cosine means that, to first order, a small step directly
down one loss would increase the other. The recorded cosines precede PCGrad
projection and AdamW updates. They cannot by themselves establish better or
worse parameter recovery.

## Reproduce

With `.[ml]` installed, run the two comparisons on CPU in fresh directories.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=examples/generated
python -m benchmarks.parameter_gradients "$D/split" --archive "$D/physics-learning-local.zip" \
  --by-coordinate --epochs 120 --record-every 5 --methods fixed gradnorm pcgrad
python -m benchmarks.parameter_gradients "$D/aggregate" --archive "$D/physics-learning-local.zip" \
  --epochs 120 --record-every 5 --methods fixed
```

Omit `--archive` to regenerate the synthetic training set locally. With the flag
the runner first compares the whole ZIP to the [CPU record](evidence/physics-learning-cpu.json)
and then checks the training array digest inside it. It reads only the manifest
and numeric training arrays. The runner writes numeric weights, sampled traces
in one JSON file per method and a report containing their hashes and held-out
scores. Models retain paired initializations and cosine learning-rate decay.

For an existing training script, pass the trace list directly.

```python
from battery.ml.anchored import OperatorStudy, train_operator

history = []
model = train_operator(
    data, OperatorStudy(epochs=120), derivatives=True, device="cpu",
    history=history, record_every=5, by_coordinate=True, balance_method="fixed",
)
print(history[-1]["cosines"]["voltage"])
```

The original API without these keywords keeps its scalar objective. The
diagnostic defaults to a single aggregate Jacobian term. With `--by-coordinate`,
each column receives a quarter of `--slope-weight` (default 0.04 in total).
This preserves the fixed objective. With adaptive balancing or projection the
columns become distinct tasks. The shared [balancer](../battery/ml/balancing.py)
also supports `annealing`, `relobralo` and `curriculum`. Annealing anchors the
first derivative objective (D_n when split). Curriculum starts with the
derivative terms and ramps in voltage. Each trace includes raw gradient norms,
pairwise cosines, effective weights, loss values and pre-optimizer update norm.
Summaries omit zero-weight and undefined directions and count negative cosines
only among the remaining samples.

## Evidence and decision

Use 24 independent draws per training amplitude (0.75, 0.85, 0.95, 1.05) for
pulse and wave drives, 192 synthetic trajectories total. Score the original
four held-out draws for each family at amplitude 0.90 against fresh direct SPMe
solutions. These are reused evaluation settings and interpolation within known
families. This exploratory check uses one seed, 120 updates and 25 diagnostic
samples (every fifth step starting at zero, plus step 119).

| Fixed objective vs voltage | Opposed samples | Median cosine | Median weighted norm / voltage norm |
| --- | ---: | ---: | ---: |
| Aggregate Jacobian | 19 / 25 | −0.724 | 0.933 |
| Negative diffusivity D_n | 16 / 25 | −0.149 | 0.045 |
| Positive diffusivity D_p | 1 / 25 | 0.933 | 0.468 |
| Negative radius R_n | 20 / 25 | −0.317 | 0.222 |
| Positive radius R_p | 21 / 25 | −0.854 | 1.271 |

The [aggregate](evidence/parameter-gradients-aggregate.json) and
[per-coordinate](evidence/parameter-gradients.json) fixed runs produced
identical weight files. Comparing both to the original uninstrumented run
gave a maximum absolute weight difference of zero on CPU. The aggregate
direction hides how closely the positive diffusivity term aligns with voltage.

| Training | Pulse RMSE (mV) | Pulse relative J error | Wave RMSE (mV) | Wave relative J error |
| --- | ---: | ---: | ---: | ---: |
| Voltage only | 0.2651 | 2.795% | 0.3452 | 3.534% |
| Fixed | 0.3208 | 2.878% | 0.3142 | 3.052% |
| GradNorm | 0.3243 | 3.326% | 0.4067 | 4.067% |
| PCGrad | 0.3303 | 2.703% | 0.2136 | 1.778% |

Voltage RMSE pools all times and draws within a family. Relative J error is
the Frobenius norm of the Jacobian error divided by that of the reference,
pooling times, draws and coordinates. PCGrad reduced Jacobian error in both
families versus fixed weights, but raised voltage error on pulses. Keep the
existing defaults. This run does not estimate parameters or count failed
fits. The earlier inverse acceptance criterion remains unevaluated here.

[Regression cases](../tests/test_modeling_parameter_gradients.py) check
fixed-weight parity, sampling independence for all six policies, masking of
undefined directions, malformed derivative shapes, nonfinite training targets,
invalid weights and changed archives. The CPU and T4 archives each passed the
original training calls with 192 × 81 × 4 derivative arrays. A smaller 48 × 81 × 4
CPU trial also passed both voltage-only and sensitivity training.
