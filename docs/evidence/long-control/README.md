# Learning particle diffusion without concentration labels

## Short review

The model learned from the diffusion equation and surface flux for 100,000
updates. On simulated smooth currents its mean surface error was **0.505%**.
On four other drive families it was **3.694%**. Current reversals were
hardest at **4.601%**. One seed establishes a baseline for the next fits.

The horizontal bars compare normalized concentration error. The four
families below the divider make up the application average above it.

![Validation, application and family errors](fig01-error.preview.jpg)

*1. Mean surface NMAPE [%] for the two evaluation sets and four application families.*

Every application family had a larger mean error than smooth validation.
The schedules differ in both shape and amplitude.

On the first reversal, the black simulation and dashed prediction show
how the surface concentration responds over 600 seconds.

![Predicted and simulated surface lithium](fig03-surface.preview.jpg)

*3. Reversal 1. Negative-particle surface lithium [mol.m-3] versus time [s]. PyBaMM SPM in black and DeepONet dashed in orange.*

The network starts turning upward before the current changes. It sees the
whole drive in advance. That matters if the intended use is live prediction.

## Normal review

Read the plots here. To check a number, open the [run report](report.md).
The [method and replay](../../long-particle-control.md) are available separately.

### What the network sees

Each update draws four currents from 10,000 virtual profiles. A width-200
DeepONet uses the complete current schedule along with radius and time.
The initial condition fixes the starting state at 50% charge. Diffusion
and surface flux constrain the solution using 5,000 collocation points.
The model sees no concentration labels.

The first reversal illustrates the test. The horizontal axis is elapsed time.
Positive current means charge, so crossing zero changes the direction of
lithium transport.

![Discharge followed by charge](fig02-current.preview.jpg)

*2. Reversal 1. Current [A] versus time [s]. Discharge at −1.25 A changes to charge at +2.50 A at 300 s.*

The sharp turn occurs halfway through this drive. Compare it with the time
of the minimum in the surface trace.

### What the model predicts

The solid line shows the synthetic reference at the negative particle
surface. The dashed line is the frozen network evaluated at that radius.

![Reversal 1 surface comparison](fig03-surface.preview.jpg)

*3. Reversal 1. Negative-particle surface lithium [mol.m-3] versus time [s]. PyBaMM SPM in black and DeepONet dashed in orange.*

The prediction smooths over the turn and bends downward near the end
while the reference continues rising. No physics fallback masked this error.

### How the drive scores compare

For each drive, divide the mean absolute surface error across 601 samples by
the simulated concentration range and express it as a percentage. Average
the drive scores equally. The two top bars each represent 16 drives.

![Mean errors by evaluation set and family](fig01-error.preview.jpg)

*1. Mean surface NMAPE [%] for the two evaluation sets and four application families.*

Smooth validation averaged 0.505% and applications averaged 3.694%.
The four drives per family averaged 2.929% for constant current, 3.707%
for a single pulse, 3.538% for a staircase and 4.601% for a reversal.

### What happened in training

The T4 resumed at 65,000 updates and completed 100,000 in 2,108.98 s of
training time. The 101 diagnostic samples show the two losses before
applying their fixed multipliers of 0.1 for diffusion and 1.0 for flux.
The vertical scale shows proportional changes. Zero values cannot appear
on this scale.

![Two physical training losses](fig04-objectives.preview.jpg)

*4. Unweighted mean squared loss versus update number on a logarithmic vertical scale. Blue denotes diffusion and orange denotes surface flux.*

Both losses fluctuate across sampled batches. Their magnitudes say little
about whether the two gradient directions agree. The next plot compares
directions before weighting. A zero gradient has no defined direction.

![Alignment and opposition of the physical gradients](fig05-alignment.preview.jpg)

*5. Cosine between diffusion and surface-flux gradients versus update number. Orange denotes opposed directions. Teal denotes alignment.*

Negative values appear throughout training. Changing the optimizer based
on this plot would require a matched comparison.

### Limits and provenance

This is one synthetic Chen2020 SPM starting state, seed 41 and input length
scale 1.0. The result does not establish measured cell accuracy, terminal
voltage prediction, parameter recovery or a benefit over labeled training.

The [run report](report.md) records the scores and captions. The [worker
record](report.json) identifies the data and trained operator by hash.
The [frozen weights](operator-000.npz) support an independent simulation
of every held-out drive.
