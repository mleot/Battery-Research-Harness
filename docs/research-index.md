# Research index

[How to cite and coverage audit](research.md) · [BibTeX](research.bib)

## Papers

**[brendel · Hybrid Operator Learning for Lithium-Ion Battery Models Combining Physics-Informed Training and Data Supervision](https://doi.org/10.1007/s13218-026-00943-x)** (2026)  
Brendel, Philipp / Singh, Yash R. / Straub, Christopher / Rosskopf, Andreas / Lorentz, Vincent / Dietrich, Felix  
[particle](#particle) · [mixed-current](#mixed-current)

**[P003 · Lithium-ion battery dataset with impedance measurements at every cycle under high current conditions](https://doi.org/10.1038/s41597-026-08948-9)** (2026)  
Ciani, Lorenzo / Patrizi, Gabriele  
[impedance-aging](#impedance-aging)

**[okane · Lithium-ion battery degradation: how to model it](https://doi.org/10.1039/d2cp00417h)** (2022)  
O'Kane, Simon E. J. / Ai, Weilong / Madabattula, Ganesh / Alonso-Alvarez, Diego / Timms, Robert / Sulzer, Valentin / Edge, Jacqueline Sophie / Wu, Billy / Offer, Gregory J. / Marinescu, Monica  
[thermal-aging](#thermal-aging) · [cycle-skipping](#cycle-skipping)

**[devie · Intrinsic Variability in the Degradation of a Batch of Commercial 18650 Lithium-Ion Cells](https://doi.org/10.3390/en11051031)** (2018)  
Devie, Arnaud / Baure, George / Dubarry, Matthieu  
[cell-holdout](#cell-holdout)

**[preger · Degradation of Commercial Lithium-Ion Cells as a Function of Chemistry and Cycling Conditions](https://doi.org/10.1149/1945-7111/abae37)** (2020)  
Preger, Yuliya / Barkholtz, Heather M. / Fresquez, Armando / Campbell, Daniel L. / Juba, Benjamin W. / Romàn-Kustas, Jessica / Ferreira, Summer R. / Chalamala, Babu  
[capacity-trend](#capacity-trend)

**[chen · Development of Experimental Techniques for Parameterization of Multi-scale Lithium-ion Battery Models](https://doi.org/10.1149/1945-7111/ab9050)** (2020)  
Chen, Chang-Hui / Brosa Planella, Ferran / O’Regan, Kieran / Gastol, Dominika / Widanage, W. Dhammika / Kendrick, Emma  
[particle](#particle) · [mixed-current](#mixed-current) · [transport-confidence](#transport-confidence) · [inversion](#inversion) · [chen2020](#chen2020) · [m50-calibration](#m50-calibration) · [drives](#drives)

**[gradnorm-paper · GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks](https://arxiv.org/abs/1711.02257)** (2017)  
Chen, Zhao / Badrinarayanan, Vijay / Lee, Chen-Yu / Rabinovich, Andrew  
[gradnorm](#gradnorm)

**[wang · Understanding and mitigating gradient pathologies in physics-informed neural networks](https://arxiv.org/abs/2001.04536)** (2020)  
Wang, Sifan / Teng, Yujun / Perdikaris, Paris  
[annealing](#annealing)

**[relobralo-paper · Multi-Objective Loss Balancing for Physics-Informed Deep Learning](https://arxiv.org/abs/2110.09813)** (2021)  
Bischof, Rafael / Kraus, Michael  
[relobralo](#relobralo)

**[yu · Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782)** (2020)  
Yu, Tianhe / Kumar, Saurabh / Gupta, Abhishek / Levine, Sergey / Hausman, Karol / Finn, Chelsea  
[pcgrad](#pcgrad)

**[conformal · A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511)** (2021)  
Angelopoulos, Anastasios N. / Bates, Stephen  
[transport-confidence](#transport-confidence)

**[P001 · Surrogate-accelerated parameterisation of physics-based Li-ion battery models](https://arxiv.org/abs/2609.10341v2)** (2026)  
Gumrukcuoglu, A. Emir / Pearson, Josh / Foster, Jamie M. / Burridge, James  
[inversion](#inversion)

**[P004 · A Physics-Informed Generalizable Estimator for Cross-Chemistry State-of-Health and Remaining-Useful-Life Prognostics of Heterogeneous Lithium-Ion Cells](https://doi.org/10.3390/math14234424)** (2026)  
Tanveer, Mohad / Kim, Heung Soo  
[impedance-aging](#impedance-aging)

**[cho · Mechanism-aware cycle skipping with discrepancy correction for Bayesian calibration of lithium-ion battery degradation models](https://arxiv.org/abs/2612.44188v1)** (2026)  
Cho, Kyeongeun / Kim, Kyunghyun / Choi, Jung-Il  
[cycle-skipping](#cycle-skipping)

**[hassanaly · Neural posterior estimation for scalable and accurate inverse parameter inference in Li-ion batteries](https://doi.org/10.1016/j.est.2026.123823)** (2026)  
Hassanaly, Malik / Randall, Corey R. / Weddle, Peter J. / Gasper, Paul J. / Kelly, Conlain / Tanim, Tanvir R. / Smith, Kandler  
[aging-posterior](#aging-posterior)

## Methods

### particle

**adaptation** [brendel](https://doi.org/10.1007/s13218-026-00943-x) · [chen](https://doi.org/10.1149/1945-7111/ab9050)

§3.3 tests transfer beyond Gaussian currents. We reproduce the Eq. 14 surface metric in a reduced 600 s sweep with validation-selected weights and a separate Fourier-scale control. Raw and recovered trajectories must be scored separately.

[software · PyBaMM](https://docs.pybamm.org/en/stable/) · [simulation · Chen2020 SPM Gaussian currents](../docs/particle-study.md)

[battery/ml/particle.py](../battery/ml/particle.py) · [docs/evidence/particle-study.json](../docs/evidence/particle-study.json) · [docs/evidence/particle-control.json](../docs/evidence/particle-control.json) · [docs/evidence/particle-switching.json](../docs/evidence/particle-switching.json) · [docs/evidence/long-control/report.md](../docs/evidence/long-control/report.md)

### mixed-current

**extension** [brendel](https://doi.org/10.1007/s13218-026-00943-x) · [chen](https://doi.org/10.1149/1945-7111/ab9050)

Brendel §3.3 Fig. 7 reports surface NMAPE below 1% only with rough Gaussian training. Appendix B Fig. 11 isolates smoothness. We added mixed currents. At 120 labels our smooth, rough and mixed application medians were 5.27%, 3.86% and 1.61%. At width 200 and 1,000 labels they were 5.70%, 4.58% and 2.37%. Rough beat smooth in both. Different profiles and 1,200 updates versus the paper’s 500,000 rough schedule preclude a direct score comparison.

[software · PyBaMM](https://docs.pybamm.org/en/stable/) · [simulation · Chen2020 SPM mixed and switching currents](../docs/application-mixtures.md)

[battery/ml/application_mixtures.py](../battery/ml/application_mixtures.py) · [docs/evidence/application-mixtures/report.md](../docs/evidence/application-mixtures/report.md) · [docs/evidence/application-large-1225/report.md](../docs/evidence/application-large-1225/report.md)

### gradnorm

**adaptation** [gradnorm-paper](https://arxiv.org/abs/1711.02257)

Exponent 1.5 with frozen targets and bounded multiplier steps. Local objectives and evaluation splits differ from the paper.

[battery/ml/balancing.py](../battery/ml/balancing.py) · [docs/evidence/training-lab.json](../docs/evidence/training-lab.json) · [docs/evidence/hnei-holdout/report.json](../docs/evidence/hnei-holdout/report.json) · [docs/evidence/matched-spme/report.json](../docs/evidence/matched-spme/report.json) · [docs/evidence/parameter-gradients.json](../docs/evidence/parameter-gradients.json)

### annealing

**adaptation** [wang](https://arxiv.org/abs/2001.04536)

First physics loss anchors peak-to-mean ratios with 0.1 smoothing weight. Local objectives and evaluation splits differ from the paper.

[battery/ml/balancing.py](../battery/ml/balancing.py) · [docs/evidence/training-lab.json](../docs/evidence/training-lab.json) · [docs/evidence/hnei-holdout/report.json](../docs/evidence/hnei-holdout/report.json) · [docs/evidence/matched-spme/report.json](../docs/evidence/matched-spme/report.json)

### relobralo

**adaptation** [relobralo-paper](https://arxiv.org/abs/2110.09813)

Temperature 1, smoothing 0.9 and 1% random lookback. Local objectives and evaluation splits differ from the paper.

[battery/ml/balancing.py](../battery/ml/balancing.py) · [docs/evidence/training-lab.json](../docs/evidence/training-lab.json) · [docs/evidence/hnei-holdout/report.json](../docs/evidence/hnei-holdout/report.json) · [docs/evidence/matched-spme/report.json](../docs/evidence/matched-spme/report.json)

### pcgrad

**adaptation** [yu](https://arxiv.org/abs/2001.06782)

Seeded projection of conflicting weighted gradients. Local objectives and evaluation splits differ from the paper.

[battery/ml/balancing.py](../battery/ml/balancing.py) · [docs/evidence/training-lab.json](../docs/evidence/training-lab.json) · [docs/evidence/hnei-holdout/report.json](../docs/evidence/hnei-holdout/report.json) · [docs/evidence/matched-spme/report.json](../docs/evidence/matched-spme/report.json) · [docs/evidence/parameter-gradients.json](../docs/evidence/parameter-gradients.json)

### transport-confidence

**adaptation** [chen](https://doi.org/10.1149/1945-7111/ab9050) · [conformal](https://arxiv.org/abs/2107.07511)

Split calibration for simulated transport errors after validation selection. The guard does not establish coverage on measured cells.

[software · PyBaMM](https://docs.pybamm.org/en/stable/)

[battery/ml/transport_confidence.py](../battery/ml/transport_confidence.py) · [docs/evidence/transport-confidence.json](../docs/evidence/transport-confidence.json)

### thermal-aging

**adaptation** [okane](https://doi.org/10.1039/d2cp00417h)

Local 90-minute SPMe pulse comparison with OKane2022 and varied cooling. Peak temperature fell from 35.08 to 31.17 °C. No lifetime comparison.

[software · PyBaMM](https://docs.pybamm.org/en/stable/)

[battery/simulation/thermal_aging.py](../battery/simulation/thermal_aging.py) · [docs/evidence/thermal-aging.json](../docs/evidence/thermal-aging.json)

### impedance-aging

**adaptation** [P003](https://doi.org/10.1038/s41597-026-08948-9) · [P004](https://doi.org/10.3390/math14234424)

SAGE recurrent constraints on six BAK cells from the impedance study. Single-protocol holdout cannot test cross-chemistry transfer.

[dataset · BAK impedance v5](https://doi.org/10.6084/m9.figshare.32578461.v5)

[battery/ml/aging.py](../battery/ml/aging.py) · [docs/evidence/physics-learning-cpu.json](../docs/evidence/physics-learning-cpu.json) · [docs/evidence/physics-learning-t4.json](../docs/evidence/physics-learning-t4.json) · [docs/evidence/physics-learning-cli.json](../docs/evidence/physics-learning-cli.json)

### inversion

**inspiration** [chen](https://doi.org/10.1149/1945-7111/ab9050) · [P001](https://arxiv.org/abs/2609.10341v2)

Artiphy motivates surrogate inference. Our four log ratios and tangent-preserving voltage correction use a local SPMe design and different targets.

[software · PyBaMM](https://docs.pybamm.org/en/stable/)

[benchmarks/physics_learning.py](../benchmarks/physics_learning.py) · [docs/evidence/physics-learning-cli.json](../docs/evidence/physics-learning-cli.json)

### chen2020

**parameterization** [chen](https://doi.org/10.1149/1945-7111/ab9050)

Use Chen2020 parameters for local simulations and surrogates. Solver comparisons measure simulation error only.

[software · PyBaMM](https://docs.pybamm.org/en/stable/)

[battery/tools/cell.py](../battery/tools/cell.py) · [docs/evidence/spme-chen2020-prediction/report.md](../docs/evidence/spme-chen2020-prediction/report.md)

### m50-calibration

**extension** [chen](https://doi.org/10.1149/1945-7111/ab9050)

Fit and evaluate local voltage corrections on validation traces. Shared parameter origins limit independence.

[software · PyBaMM](https://docs.pybamm.org/en/stable/) · [dataset · Chen LG M50 validation](https://doi.org/10.5281/zenodo.4032561)

[benchmarks/m50_validation.py](../benchmarks/m50_validation.py) · [docs/evidence/measured-calibration.json](../docs/evidence/measured-calibration.json) · [docs/evidence/measured-dynamics.json](../docs/evidence/measured-dynamics.json) · [docs/evidence/lg-m50-transfer/report.md](../docs/evidence/lg-m50-transfer/report.md)

### drives

**original** [chen](https://doi.org/10.1149/1945-7111/ab9050)

Compare frozen corrections with nominal SPMe on held-out measured drive windows. These are different cells from the parameter study.

[software · PyBaMM](https://docs.pybamm.org/en/stable/) · [dataset · Yao LG M50LT drives](https://doi.org/10.14279/depositonce-21133)

[benchmarks/drive_cycles.py](../benchmarks/drive_cycles.py) · [docs/evidence/tu-berlin-drives/report.md](../docs/evidence/tu-berlin-drives/report.md) · [docs/evidence/drive-scale/report.md](../docs/evidence/drive-scale/report.md)

### cell-holdout

**extension** [devie](https://doi.org/10.3390/en11051031)

Predict processed voltage windows without test-cell measurements. The training mean won on all three unseen cells. The source study examines degradation variability.

[dataset · BatteryLife v10 HNEI](https://doi.org/10.5281/zenodo.18646655)

[battery/ml/cell_holdout.py](../battery/ml/cell_holdout.py) · [docs/evidence/hnei-holdout/report.md](../docs/evidence/hnei-holdout/report.md)

### capacity-trend

**extension** [preger](https://doi.org/10.1149/1945-7111/abae37)

Single LFP sample and comparable cycle groups instead of the full chemistry matrix.

[dataset · Sandia via BEEP](https://www.batteryarchive.org/snl_study.html)

[battery/tools/aging_report.py](../battery/tools/aging_report.py) · [docs/evidence/snl-lfp-aging/report.md](../docs/evidence/snl-lfp-aging/report.md)

### remote-capacity

**original** 

Local selection and capacity checks. No paper attribution or archived score assigned.

[dataset · Battery Data Alliance v0.2.0](https://doi.org/10.5281/zenodo.22230066)

[benchmarks/measured_remote_capacity.py](../benchmarks/measured_remote_capacity.py)

### cycle-skipping

**adaptation** [okane](https://doi.org/10.1039/d2cp00417h) · [cho](https://arxiv.org/abs/2612.44188v1)

Solvent-limited SEI only, with fixed anchors and a three-node voltage correction in place of iterative posterior updates.

[software · PyBaMM](https://docs.pybamm.org/en/stable/)

[battery/simulation/cycle_skipping.py](../battery/simulation/cycle_skipping.py) · [docs/evidence/accelerated-inference/report.md](../docs/evidence/accelerated-inference/report.md)

### aging-posterior

**adaptation** [hassanaly](https://doi.org/10.1016/j.est.2026.123823)

Single log diffusivity and a conditional histogram trained on simulated voltages. Synthetic current transfer only.

[software · PyBaMM](https://docs.pybamm.org/en/stable/)

[battery/ml/aging_posterior.py](../battery/ml/aging_posterior.py) · [docs/evidence/accelerated-inference/report.md](../docs/evidence/accelerated-inference/report.md)
