# Can training currents improve transfer to new loads?

## Short review

**Use a mixture for this application benchmark.** At the same budget, mixed
training gave 1.61% median surface error on 16 application profiles, compared
with 3.86% for rough and 5.27% for smooth Gaussian training. On 24 fresh
switching profiles the mixed model still missed by 7.56%. The benefit depends
on what the model will face.

Each row below is one test set. Read left for smaller error. Color shows the
training distribution. GRF means Gaussian random field.

![Comparison of application, switching and Gaussian test errors](errors.preview.jpg)

Figure 1. Surface NMAPE (%) on four held-out sets. Points mark seed medians and lines span the observed range.

The smooth and rough models each had the lowest median on their own type of
Gaussian current. This is a small synthetic particle experiment. It does not
establish voltage accuracy on measured cells.

## Normal review

Read down this page to inspect the recorded fits. The [scores](report.md)
and [full-precision record](report.json) are included. No rerun is needed.

### What entered the network?

We compared three distributions with the same training budget. Two use
periodic Gaussian currents with length scales 1 and 0.1. The third uses
equal numbers of smooth currents, pulses, staircases and reversals. Both
the 120 labeled and 1,200 unlabeled currents per distribution follow that
distribution. Here are four separate inputs on the same one-second grid.

![Smooth, pulse, staircase and reversal examples](inputs.preview.jpg)

Figure 2. First four mixed training currents (A) over 600 s. Positive current charges the cell.

The timing and levels of the steps vary. No training or virtual current
duplicates an evaluation trace. The mixed model does see similar families.
The 16 application cases represent four shapes at four signed amplitudes
each. The linear branch makes scaled copies closely related.

### How did the network use the data?

PyBaMM supplied 21 radial concentration samples at each of 601 times,
starting at 50% SOC and 25 °C in a Chen2020 single-particle model. The
network takes the entire planned current. Separate radius and time networks
combine with its current representation to predict a concentration change.

At each of 1,200 updates, 12 labeled profiles contributed field errors.
Four virtual profiles supplied a diffusion equation and a surface flux
constraint at 512 collocation pairs. We added the field and boundary losses
to 0.1 times the diffusion loss. Three initializations were paired across
all distributions. All nine fits finished before test trajectories were loaded.

### Where does the difference show up?

Follow the dark PyBaMM reference down during discharge, then watch it
recover after the dashed line. Colored curves show one paired initialization.
The output is concentration at the surface of the negative particle.

![Model estimates and reference during and after a discharge pulse](pulse.preview.jpg)

Figure 3. Negative particle surface concentration (mol/m³) versus time (s) for seed 41. The −2.5 A pulse returns to zero at 300 s.

All three estimates miss the sharp minimum. Across the four pulse amplitudes
the median errors were 5.62% for smooth, 4.88% for rough and 2.24% for mixed.

### How should the comparison be read?

For each drive, divide the mean absolute surface error by that drive’s
reference concentration range. Average those percentages within each test
set, then take the median over seeds. Mixed training beat both alternatives
for each paired seed on applications and switching. The seed ranges in
Figure 1 reflect optimization variability on a single set of currents.

Scores use raw predictions. No profiles were dropped or recovered with
physics. The [run report](report.md) covers solver warnings and gradient
diagnostics. The setup changes the labeled and virtual inputs together,
so these results cannot identify which source drove the improvement.
[Reproduction and limits](../../application-mixtures.md) describe the larger
optional experiment. The default predictor is unchanged.
