# Does smooth validation error predict performance on other currents?

## Short review

This snapshot covers the December 24, 2026 attempt. The [recovery runner](../../particle-recovery.md)
later completed both hybrid fits. The checkpoint and queue status below describe the original attempt.

On 16 application drives the physics-only baseline averaged 3.694% surface NMAPE and data only averaged 9.958%. On 16 smooth validation drives the ranking reversed, with 0.505% for physics and 0.146% for data.

Compare the blue and orange bars within each row. The control has the lower error on every application family.

![Validation and application error](scores.preview.jpg)

*Figure 1. Mean negative-particle surface NMAPE [%]. Lower is better. The four groups below the divider make up the application average.*

A lost connection interrupted fixed hybrid training. The final verified local checkpoint contains 5,000 of 100,000 updates. The command timed out after 600 s. Annealing stayed queued. Neither hybrid has a final score. No retry or rough-current training ran.

## Normal review

Read the results here without rerunning training. The question is whether the advantage on smooth currents transfers to changing loads.

1. Reuse the scored physics-only control. Train a data-only DeepONet using 10,000 smooth synthetic concentration labels. Both runs use width 200, seed 41, length scale 1.0 and 100,000 Adam updates on a Tesla T4. The physics control uses 10,000 virtual profiles, diffusion weight 0.1, boundary weight 1 and no labels. The data fit uses label weight 1 and zero physics weights.
2. Evaluate frozen predictions against the same Chen2020 SPM trajectories at 50% initial charge. The model sees the whole 600 s current profile. Evaluate negative-particle surface concentration once per second from 0 through 600 s. For each drive, divide the mean absolute error by the reference range and express it as a percentage. Average equally across drives. Each application group contains four drives.
3. Verify both stored operators against all 32 profiles on CPU. All reported group and validation scores reproduced within relative tolerance 1e-5 and absolute tolerance 1e-7. The application mean passed the replay check. No refitting or fallback.

### One model wins on smooth validation, the other on applications

Read across each row in percent. The aggregate application result gives each of the four groups equal weight.

| Inputs | Physics only | Data only |
| --- | ---: | ---: |
| Validation | 0.505% | 0.146% |
| Applications | 3.694% | 9.958% |
| Constant | 2.929% | 7.356% |
| Pulse | 3.707% | 11.659% |
| Staircase | 3.538% | 11.488% |
| Reversal | 4.601% | 9.330% |

The horizontal axis shows error relative to the reference concentration range. Blue shows the physics control and orange the data fit.

![Validation and application error](scores.preview.jpg)

*Figure 1. Mean negative-particle surface NMAPE [%]. Lower is better. The four groups below the divider make up the application average.*

The data model was most accurate on validation. Its largest application error occurred on pulses. The physics control also lost accuracy on application drives.

### Execution and scope

A lost connection interrupted fixed hybrid training. The final verified local checkpoint contains 5,000 of 100,000 updates. The command timed out after 600 s. Annealing stayed queued. Neither hybrid has a final score. No retry or rough-current training ran.

Two T4 sessions ran. The observed account balance fell from 598.80 to 597.42 units. No credits were purchased. The CLI reported zero sessions and zero active assignments after exit.

This is one seed on synthetic particle diffusion. The application profiles have appeared in earlier studies. No measured-cell or voltage conclusion follows. The relative ranking of hybrid training is unresolved.

The [run record](report.md) gives the protocol and captions. The [saved scores and diagnostics](report.json) include input hashes and training settings. The [original control](../long-control/README.md) shows an example current and concentration trace.
