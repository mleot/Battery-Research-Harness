# Negative-particle diffusion under smooth-current training

## Run record

1. Sample four currents per update from 10,000 smooth virtual profiles.
   Length scale 1.0, seed 41, prescribed currents over 600 s, positive on charge.
2. Train one width-200 DeepONet on the diffusion equation and surface flux
   with fixed weights 0.1 and 1.0, respectively. Enforce the initial condition
   by construction. Use 5,000 collocation points and zero concentration labels.
3. Train on a Tesla T4 for 100,000 updates, resuming at 65,000. Record 101
   diagnostic samples before updates. Training time was 2,108.98 s.
4. Compare the frozen operator with Chen2020 single-particle simulations
   starting at 50% charge. Evaluate the negative particle surface on 601
   samples, one per second from 0 to 600 s. No fallback or refitting.

## Scores

Surface NMAPE is the mean absolute concentration error divided by the
reference range within each drive, expressed as a percentage. Averages
weight each drive equally. Lower is better.

| Inputs | Drives | Mean surface NMAPE |
| --- | ---: | ---: |
| Smooth Gaussian validation | 16 | 0.505% |
| All application drives | 16 | 3.694% |
| Constant current | 4 | 2.929% |
| Single pulse | 4 | 3.707% |
| Staircase | 4 | 3.538% |
| Current reversal | 4 | 4.601% |

## Figure captions

1. Mean surface NMAPE [%] for the two evaluation sets and four application families.
2. Reversal 1. Current [A] versus time [s]. Discharge at −1.25 A changes to charge at +2.50 A at 300 s.
3. Reversal 1. Negative-particle surface lithium [mol.m-3] versus time [s]. PyBaMM SPM in black and DeepONet dashed in orange.
4. Unweighted mean squared loss versus update number on a logarithmic vertical scale. Blue denotes diffusion and orange denotes surface flux.
5. Cosine between diffusion and surface-flux gradients versus update number. Orange denotes opposed directions. Teal denotes alignment.

## Scope and evidence

One seed, one synthetic starting state and no comparison with another
100,000-update arm yet. The operator sees the whole current program.
Voltage, parameter recovery and physical cell measurements are outside
this evaluation.

The [worker report](report.json) is unchanged. It records scores, training
history, software versions and SHA-256 digests. The [numeric operator](operator-000.npz)
and [replay command](../../long-particle-control.md) recover the plotted
trajectories without keeping a second copy of the training archive.
