# Can adaptive training improve voltage and electrolyte estimates together?

## Short review

Linear with annealing was the sole validation choice on the joint voltage and salt frontier. Median validation RMSE was 0.009224 mV and 0.579340 mol/m³. Median test RMSE was 0.026393 mV and 1.793431 mol/m³. Fixed linear weights gave 0.110532 mV and 2.248414 mol/m³ on the same test set.

The independent check reused the model settings on 24 new simulated drives. Voltage RMSE fell from 0.027969 mV with data only to 0.012553 mV with annealing. Salt RMSE fell from 0.897423 to 0.794055 mol/m³. All arms kept the physical solver. The comparison covers short synthetic drives.

Read the four bars from top to bottom. They compare the same linear architecture with different training signals. Shorter is better.

![voltage](fig03-voltage.preview.jpg)

*Figure 3. Median voltage RMSE in mV on 24 fresh simulated drives. Annealing produced the smallest error. Adding the PDE with fixed weights increased error relative to data only.*

## Normal review

Read the plots here without regenerating the study. The [interactive viewer instructions](../../matched-spme.md) explain how to switch models, follow one time step or compare gradient directions.

### Follow one pulse drive

The simulator supplied current, initial charge, temperature and a reference trajectory. The solver advanced the solid states and a linear approximation of the electrolyte. The network corrected the salt field. A nonlinear physical equation converted those states and current into terminal voltage. The graph compares prediction and reference over the full window at 5 s intervals.

![pulse](fig01-pulse.preview.jpg)

*Figure 1. Terminal voltage in V over 600 s for Pulse 01 at 70% charge and 15 °C. The dashed linear prediction with annealing (seed 113) nearly covers the SPMe reference.*

The lines overlap at this scale. A voltage plot alone cannot tell us whether the model learned the salt field.

### Choose on validation

We compared eight architectures, six training policies and seeds 113, 127 and 139. Each fit used 200 updates with eight labeled and 128 virtual profiles available. Each update sampled four from each source. The 144 training loops took 392.35 s in sum on CPU. Seed batches overlapped.

The five objectives covered the salt equation, field, voltage, face transport and 5 s voltage changes. Annealing uses the physics gradient to rescale the four labeled objectives. The viewer records 21 samples before updates. The plot below shows the 48 combinations on 24 validation drives. Moving left improves voltage and moving down improves salt.

![front](fig02-front.preview.jpg)

*Figure 2. Each point shows median validation voltage RMSE in mV on a log axis and salt RMSE in mol/m³. The lower left point is linear with annealing.*

Linear with annealing was the sole validation choice on the joint voltage and salt frontier. Median validation RMSE was 0.009224 mV and 0.579340 mol/m³. Median test RMSE was 0.026393 mV and 1.793431 mol/m³. Fixed linear weights gave 0.110532 mV and 2.248414 mol/m³ on the same test set.

The 32 test drives comprise 12 pulses, 12 chirps and eight constants. Earlier studies inspected these drives, so we also checked an additional set.

### Change the training signal

We froze the linear choice. The two hybrid reruns reproduced the original tensors for each seed. Physics only removed labels. Data only removed the equation penalty. All four retained the physical baseline. We then solved 24 new drives starting at 50% or 60% charge and 20 or 30 °C. These conditions fall between the training settings.

Compare the two hybrid bars with the data-only result. Each bar summarizes the root mean square over drives, then the median across seeds.

![voltage](fig03-voltage.preview.jpg)

*Figure 3. Median voltage RMSE in mV on 24 fresh simulated drives. Annealing produced the smallest error. Adding the PDE with fixed weights increased error relative to data only.*

A voltage gain could hide an electrolyte error. The next plot uses the same models and drives and scores all 60 salt positions.

![salt](fig04-salt.preview.jpg)

*Figure 4. Median salt RMSE in mol/m³ on the same fresh drives. The advantage over data only is smaller here than for voltage.*

| Fresh linear comparison | Voltage RMSE (mV) | Salt RMSE (mol/m³) |
| --- | ---: | ---: |
| Physics only | 0.135611 | 1.860063 |
| Data only | 0.027969 | 0.897423 |
| Fixed hybrid | 0.079705 | 1.178606 |
| Annealed hybrid | 0.012553 | 0.794055 |

Annealing beat data only on both errors for every seed. The absolute gains depend on the simulated chemistry, training budget and reference solver. No uncertainty filter or fallback intervened. These results cannot establish measured-cell accuracy, parameter recovery or long-term stability.

### Evidence

Use the [run report](report.md) for recorded scores and captions, [fit summaries](report.json) for settings and hashes, [paired scores](controls.json) for the 288 fresh predictions and [viewer snapshot](viewer.json.gz) for the example trajectories and sampled diagnostics.
