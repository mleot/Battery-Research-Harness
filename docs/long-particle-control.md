# Smooth-current particle control

This is the physics-only baseline for the [large comparison](training-lab.md#inspect-and-sequence-the-long-fits).
A single seed can verify the training and evaluation pipeline. Establishing a
hybrid advantage requires matched data and hybrid controls and independent
repeats. No model from this study is installed as a serving default.

[Read the illustrated results](evidence/long-control/README.md) for a current reversal,
the resulting surface error and the training diagnostics.

## Inspect the frozen run

From the repository root, with the simulation extra installed, run this with
an unused output filename.

```sh
PYBAMM_DISABLE_TELEMETRY=true python -m benchmarks.long_control long-control.html
```

This regenerates all 32 reference trajectories locally with PyBaMM, checks
the numerical operator against the digest in [the frozen report](evidence/long-control/report.json),
and verifies the six stored group and aggregate scores before writing a
self-contained HTML inspector. It needs no training archive, cloud session
or PyTorch. The archived run used PyBaMM 26.12.0.0 for the reference data.

## Inputs, physics and learning

* The input is an entire 600 s current program on a one-second grid. The
  branch has access to all 601 samples. This is an offline operator for
  prescribed drives. Use [the SPMe stream](transport-stream.md) for causal
  packet-by-packet prediction.
* The model is a width-200 DeepONet with a linear current branch, radial and
  temporal features, temporal Fourier scale 10 and seed 41. It predicts
  negative-particle lithium concentration in mol/m³ in the Chen2020 SPM
  starting at 50% charge. It does not predict terminal voltage.
* Each update draws four currents from 10,000 virtual smooth profiles
  (length scale 1.0). The drive archive also contains 10,000 simulated labels
  per scale. **Zero concentration labels were used by this arm.** The
  `labels` field records the shared design size. The data weight is zero.
* The loss uses weight 0.1 on the diffusion equation and 1 on surface flux.
  There are 5,000 Hammersley points, a hard initial condition and no
  additional inventory penalty. Adam follows the original full-length
  schedule across restarts.

## Evaluation

For each drive, divide the mean absolute surface concentration error over
601 samples by the reference concentration range for that drive. Multiply by
100 to get surface NMAPE in percent. Each drive contributes equally. The
16 smooth validation drives and 16 application drives are disjoint. The four
application groups each use four signed amplitudes. Current is charging-positive.
The same application functions have been used in earlier exploratory studies.
All errors are raw predictions without fallback.

| Held-out inputs | Drives | Mean surface NMAPE |
| --- | ---: | ---: |
| Smooth Gaussian validation | 16 | 0.505% |
| Constant current | 4 | 2.929% |
| Single pulse | 4 | 3.707% |
| Staircase | 4 | 3.538% |
| Current reversal | 4 | 4.601% |
| All application drives | 16 | 3.694% |

Reversals had the largest group error. Even after 100,000 updates, the
smooth validation set understated errors on every application family.
The different current shapes and amplitudes vary together, so these results
cannot establish which characteristic caused the gap.

## Execution record

Job 4 ran on a Colab Tesla T4 with PyTorch 2.14.1+cu130. It saved 65,000
updates in the first session and resumed for 35,000 in the second. The
training loop took 2,108.98 seconds in total. At the observed rate of
1.32 units per hour, the loop alone corresponds to about 0.77 units.
Setup, transfers and checkpoint synchronization add overhead. This is
an estimate, separate from the account balance.

The first checkpoint's SHA-256 was
`2a35c53fb1503327a9562b6a6859de2c9ebe8ef4e4c245d21b0cee474b100d22`.
Its configuration and diagnostic history matched the corresponding prefix
of the final checkpoint. The [report](evidence/long-control/report.json)
records the final digest, environment, data and code hashes and all 101
diagnostic samples. Each sample describes the gradient before an optimizer
update. The viewer numbers those updates from one. The published numeric
operator matched the final checkpoint arrays exactly.

The other seven comparisons remain queued. Next compare job 3 (data only),
job 2 (fixed hybrid) and job 1 (adaptive hybrid) on these same smooth
inputs. The four rough-current jobs have a different update budget. See
[the dispatcher](training-lab.md#inspect-and-sequence-the-long-fits) for
explicit limits and how to resume a partial fit. No unattended job is
needed to replay this result.
