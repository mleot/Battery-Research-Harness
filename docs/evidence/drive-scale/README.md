# Does a wider neural network improve measured drive-cycle predictions?

## Short review

**Only slightly, and inconsistently across seeds.** Widening the multilayer
perceptron (MLP) from 32 to 192 units reduced mean profile error for 3/5
seeds. Widening the time-delay network (TDNN) helped 4/5. Every fit passed
4 of 8 drives. Keep the existing predictor.

Each row below shows five runs on the same eight evaluation profiles. Further
left is better. The last row removes SPMe concentrations from the network
inputs while retaining the same simulated voltage baseline.

![Paired seeds by architecture and width](fig01-seeds.preview.jpg)

**Figure 1.** Mean profile RMSE in mV for each seed. Black ticks mark medians. The red line marks dynamic ridge.

MLP-192 reached a median of 6.577 mV before the peak-current guard, versus
6.617 mV for MLP-32, 7.225 mV for dynamic ridge and 13.656 mV for nominal
SPMe. With the guard active, MLP-192 scored 8.012 mV and MLP-32 scored
7.976 mV. The width advantage changes direction.

This is an exploratory replay. Training used one cell. Both evaluation
cells were previously inspected, and each drove different profiles.

## Full review

Read the measurements and predictions below together. The figures show
the first evaluation drive, CSHVC on NMC068, and the first seed, 17.
The voltage example includes a regression.

### From the cycler to the solver

The run verified the archive ranges and used four 300 s starts on NMC063
at 25 °C for training. At evaluation time, measured current drives the same
isothermal Chen2020 SPMe. The black trace shows demand changing from rest
to repeated discharge pulses.

![Current supplied to SPMe on CSHVC](fig02-current.preview.jpg)

**Figure 2.** Measured CSHVC current in A versus time in s. Negative current denotes discharge.

The blue trace shows one of six simulated concentration channels. It falls during
sustained discharge and relaxes toward its initial value during idle.

![One simulated concentration channel](fig03-electrolyte.preview.jpg)

**Figure 3.** Simulated positive-electrode electrolyte concentration in mol/m³ versus time in s on CSHVC.

The model also reads particle surface and average concentrations and the
corresponding negative-electrode fields. All six channels are simulated.
The network adds a voltage correction without changing the SPMe states.

### What the network learned

The training target is the difference between measured and simulated
terminal voltage. The MLP reads present features including filtered current.
The TDNN also sees their values 0.1, 1 and 5 s earlier. No measured voltage
enters the input features.

Each network received 350 AdamW updates. The curve below shows training
error on the four NMC063 profiles every 50 updates. The weights and scaling
were frozen before reading the two evaluation cells.

![Training error by update](fig04-fitting.preview.jpg)

**Figure 4.** TDNN-192 training RMSE in mV by update on NMC063, seed 17. It fell from 17.545 to 1.414 mV.

Widening the TDNN lowered error by a paired median of 0.168 mV. Including
concentration channels lowered it by a paired median of 0.199 mV but helped
only 3/5 seeds. More inputs also add parameters, so the isolated effect of
physical information remains uncertain.

### Where the transfer failed

The final plot overlays red measured voltage, black nominal SPMe and the
blue corrected trace. During high demand near 190 s the correction pulls
voltage below the measured values.

![Measured voltage and paired predictions on CSHVC](fig05-voltage.preview.jpg)

**Figure 5.** Measured, SPMe and TDNN-192 terminal voltage in V versus time in s on CSHVC, seed 17. RMSE rose from 10.945 to 12.899 mV.

FTP-72 also regressed. HWFET and US06 exceeded the training peak of
7.775406 A, so guarded predictions use SPMe throughout those drives.
FTP-75, PDTCB, PDMHC and OCTBC cleared the 10% target against SPMe and
static ridge. All 25 fits completed. The one-thread replay took 36.86 s,
including 6.11 s of network training.

### What these results cover

The eight evaluation drives belong to NMC068 and NMC069. These short,
rested, discharge-only windows cannot establish performance under regeneration,
aging or another temperature. Figures show every sixth knot. Each profile
score uses all 3,300 samples. Seeds measure training variability, and the
number of independent evaluation cells remains two.

Jiaqi Yao, [Lithium-Ion Battery Drive Cycle Dataset](https://doi.org/10.14279/depositonce-21133),
Technische Universität Berlin, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The study uses selected starts, derived scores and downsampled illustrations.

[Recorded scores and captions](report.md) · [Full-precision run and plotted samples](report.json) · [Method and reproduction](../../drive-scale.md)
