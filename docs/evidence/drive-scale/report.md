# Paired neural voltage correction on TU Berlin M50LT drives

## Outcome

Every fit passed 4 of 8 profiles. No architecture clears the all-profile gate.
The median unguarded score for MLP-192 was 6.577 mV. Nominal SPMe scored
13.656 mV, static ridge 10.571 mV and dynamic ridge 7.225 mV. These are
means of eight profile RMSEs, then medians over five seeds where applicable.
The guarded score substitutes SPMe on the two drives above the training peak.

## What ran

1. Verify both byte ranges and open four NMC063 drives at 25 °C. Use
   the first 300 s of motion after idle with a fixed full-charge start.
2. Simulate Chen2020 SPMe at 3,300 native knots per drive. Fit dynamic
   and static ridge controls. Derive current history and concentration inputs.
3. Fit 25 networks on measured minus simulated terminal voltage. Use 350
   AdamW updates, 64 samples per training profile per update and matched
   index schedules for seeds 17, 41, 73, 101 and 137.
4. Freeze coefficients, networks and scaling before reading the eight
   evaluation profiles. Score every native knot on NMC068 and NMC069.
   Both cells and their profiles were previously inspected in a separate study.

The recorded CPU replay used one Torch thread, 6.11 s for the 25 fits and
36.86 s total. Training time includes optimizer initialization. No cloud runtime.

## Model comparison

All errors are in mV. Training is median final training RMSE. The range
covers seed means before the peak-current guard. I denotes current features
only in the correction network. All rows use the SPMe baseline.

| Model | Parameters | Training | Median | Min–max | Guarded |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP-32 | 2,625 | 1.727 | 6.617 | 6.296–7.337 | 7.976 |
| MLP-192 | 77,185 | 1.650 | 6.577 | 6.327–6.876 | 8.012 |
| TDNN-32 | 3,969 | 1.605 | 6.701 | 6.560–7.222 | 8.088 |
| TDNN-192 | 85,249 | 1.479 | 6.603 | 6.126–6.856 | 8.003 |
| TDNN-192 (I) | 80,641 | 1.436 | 6.835 | 6.248–7.117 | 8.193 |

Subtract the reference from the candidate within each seed, then take
the median of those five differences. Negative means lower error.

| Candidate | Reference | Paired median (mV) | Lower error |
| --- | --- | ---: | ---: |
| MLP-192 | MLP-32 | −0.082 | 3/5 |
| TDNN-192 | TDNN-32 | −0.168 | 4/5 |
| TDNN-192 | TDNN-192 (I) | −0.199 | 3/5 |

## Per-drive diagnostic

TDNN-192 is the larger time-delay model with simulated concentrations. Its
column gives median profile RMSE across seeds. The other columns are fixed
controls. All values are in mV. The first four profiles belong to NMC068,
the rest to NMC069.

| Drive | SPMe | Static | Dynamic | TDNN-192 | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| CSHVC | 10.945 | 15.562 | 13.302 | 12.899 | Worse than SPMe |
| FTP-72 | 11.512 | 17.545 | 14.260 | 13.947 | Worse than SPMe |
| FTP-75 | 15.534 | 10.593 | 6.994 | 5.412 | Pass |
| HWFET | 11.114 | 12.117 | 5.515 | 5.410 | Above peak |
| US06 | 11.422 | 8.854 | 6.002 | 5.762 | Above peak |
| PDTCB | 10.255 | 8.129 | 4.627 | 4.619 | Pass |
| PDMHC | 19.536 | 4.251 | 1.300 | 0.598 | Pass |
| OCTBC | 18.928 | 7.516 | 5.796 | 4.019 | Pass |

Pass requires at least 10% lower RMSE than SPMe and static ridge on that
drive, plus peak discharge within 7.775406 A. The diagnostic network output
on HWFET and US06 is excluded from guarded use. The standard predictor
remains unchanged. There were no failed fits or missing drives.

## Figure captions

1. Mean profile RMSE in mV for each seed. Black ticks mark medians. The red line marks dynamic ridge.
2. Measured CSHVC current in A versus time in s. Negative current denotes discharge.
3. Simulated positive-electrode electrolyte concentration in mol/m³ versus time in s on CSHVC.
4. TDNN-192 training RMSE in mV by update on NMC063, seed 17. It fell from 17.545 to 1.414 mV.
5. Measured, SPMe and TDNN-192 terminal voltage in V versus time in s on CSHVC, seed 17. RMSE rose from 10.945 to 12.899 mV.

Time traces illustrate every sixth knot on the first evaluation profile.
The training curve samples the full training loss every 50 updates. The score
record contains full-precision errors, independent of plotted subsampling.

## Limits and provenance

One training cell, two previously inspected evaluation cells and distinct drive
profiles confound cell effects with current history. Only rested 25 °C starts
with discharge and idle are covered. No regeneration, later state of charge,
other temperatures or aging conditions were validated. Concentrations are
simulated features. The target is terminal voltage only.

Jiaqi Yao, [Lithium-Ion Battery Drive Cycle Dataset](https://doi.org/10.14279/depositonce-21133),
Technische Universität Berlin, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Adapted as selected 300 s windows, downsampled illustrations and model scores.
The [run record](report.json) includes archive and member digests, code hashes,
PyBaMM 26.12.1.0, Torch 2.16.0 and NumPy 2.5.5. See the [method](../../drive-scale.md).
