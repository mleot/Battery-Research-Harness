# Matched electrolyte operators and hybrid objectives

## Protocol

1. Simulate Chen2020 SPMe trajectories on a 5 s grid from 0 to 600 s. Positive current charges the cell. Use eight labeled and 128 virtual drives, drawing four of each per update. Reserve 24 profiles for validation and 32 for testing (12 pulses, 12 chirps and eight constants).
2. Fit eight architectures with six gradient policies and three seeds (113, 127, 139). Use width 48, 200 updates and learning rate 0.004. The starting weights for PDE, salt, voltage, flux and voltage change are 10, 1, 1, 0.1 and 0.1. Save 21 diagnostics per fit before the sampled updates. The 144 training loops took 392.35 s in sum on CPU. Seed batches overlapped. This sum measures neither wall time nor cloud units.
3. Score the full nonlinear voltage readout and all 60 electrolyte positions. For each seed take the root mean square over drives of their RMSEs. Report medians across seeds separately by split. Use validation alone for simultaneous minimization. Test scores have been inspected in earlier experiments.
4. Freeze the selected architecture and compare four linear arms under the same initialization seeds and update budget. Check both hybrid tensor sets for exact equality with the original fits. After fitting, solve 24 additional drives from forcing seed 9432026 with 50% or 60% initial charge and 20 or 30 °C. These settings interpolate within the original range. Score every model on every drive. No uncertainty filter or fallback is applied.

## Results

Linear with annealing was the sole validation choice on the joint voltage and salt frontier. Median validation RMSE was 0.009224 mV and 0.579340 mol/m³. Median test RMSE was 0.026393 mV and 1.793431 mol/m³. Fixed linear weights gave 0.110532 mV and 2.248414 mol/m³ on the same test set.

| Fresh linear comparison | Voltage RMSE (mV) | Salt RMSE (mol/m³) |
| --- | ---: | ---: |
| Physics only | 0.135611 | 1.860063 |
| Data only | 0.027969 | 0.897423 |
| Fixed hybrid | 0.079705 | 1.178606 |
| Annealed hybrid | 0.012553 | 0.794055 |

All controls retain the physical baseline. The physics-only arm uses the equation residual without labels. Data only drops the residual. Annealing adjusts label weights using the physics gradient. The annealed fit beat data only on both fresh errors for each of the three seeds. The comparison uses the same simulated chemistry throughout. It cannot establish performance on measured cells, long sequences or parameter recovery.

## Figure captions

1. Terminal voltage in V over 600 s for Pulse 01 at 70% charge and 15 °C. The dashed linear prediction with annealing (seed 113) nearly covers the SPMe reference.
2. Each point shows median validation voltage RMSE in mV on a log axis and salt RMSE in mol/m³. The lower left point is linear with annealing.
3. Median voltage RMSE in mV on 24 fresh simulated drives. Annealing produced the smallest error. Adding the PDE with fixed weights increased error relative to data only.
4. Median salt RMSE in mol/m³ on the same fresh drives. The advantage over data only is smaller here than for voltage.

## Record

Use report.json for the 144 fits, 48 median comparisons and fingerprints, controls.json for the 12 paired fits and all 288 fresh scores, and viewer.json.gz for four selected trajectories per fit and the diagnostic history. The original label archives are identified by their SHA-256 digests. Replay used PyBaMM 26.12.1.0 and torch 2.16.0. The additional controls use the replay environment. The drive archive and model bundles stay local.
