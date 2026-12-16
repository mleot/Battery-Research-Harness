# Physics ML experiments on Colab

[Open a fresh notebook from GitHub](https://colab.research.google.com/github/mleot/Battery-Research-Harness/blob/codex/colab-physics-learning/examples/Battery_Physics_ML.ipynb) · [Notebook source](../examples/Battery_Physics_ML.ipynb) · [CPU evidence](evidence/physics-learning-cpu.json) · [Colab T4 evidence](evidence/physics-learning-t4.json)

## Run from a terminal or Python

The [official Google Colab CLI](https://github.com/googlecolab/google-colab-cli) manages a fresh named T4 session. The [project runner](../scripts/colab_study.py) sends the repository notebook directly to that session. It never opens a shared notebook, mounts Drive, buys units or stops unrelated sessions. You can use the same checkout in a terminal or an IDE.

With a Python 3.12 environment active in the repository root, install the prerequisites once. Use the Google account that has your Colab plan. Complete any required [Colab terms](https://colab.research.google.com/pro/terms) review in the browser.

```sh
python -m pip install -e ".[ml]"
uv tool install google-colab-cli==0.8.1
colab usage
```

The first `colab usage` prints a Google sign-in link. Review its permissions and enter the authorization code only at the local CLI prompt. The experiment uses Colab compute and public sources. The CLI may also request Google Cloud and Drive permissions for other features. Keep credentials out of the repository. Subsequent jobs use the CLI’s saved sign-in.

Start one run from the repository root with a new directory name.

```sh
python -m scripts.colab_study examples/generated/t4-001
```

Alternatively, call it from Python.

```python
from pathlib import Path
from scripts.colab_study import run_study

report = run_study(Path("examples/generated/t4-002"))
```

The runner checks for a positive compute balance and requests one T4. This check does not identify the source of the units or cap consumption. The notebook requires CUDA and a T4 in CLI mode. Its browser mode still supports CPU runs. The CLI copies the notebook to the output directory, writes `Battery_Physics_ML_output.ipynb` with outputs, downloads the ZIP, requests session shutdown and recomputes the scores locally. Only a successful check against the pinned science revision and device produces `verified.json`.

The execution limit is 30 minutes, with a ten-minute timeout without output. Allocation, download and teardown have separate limits. The runner attempts release on exceptions and Ctrl-C. A killed process, failed network or interrupted allocation can leave an assignment active. Inspect the session in a second terminal and use the last command only to cancel or recover a stranded job.

```sh
colab usage
colab sessions
session=$(cat examples/generated/t4-001/session.txt)
colab status -s "$session"
colab stop -s "$session"
```

**Acceptance evidence.** [Lifecycle tests](../tests/test_modeling_colab.py) simulate allocation, execution, download, timeouts and cleanup, reject an unconfirmed balance, preserve existing runs and reject a CPU result. The CPU evidence below comes from a local kernel. The [live CLI report](evidence/physics-learning-cli.json) records the GPU allocation, archive digest, timings and paired scores.

## Intent and use

Test whether adding physical structure improves two different decisions. Can a battery researcher estimate particle properties under model mismatch? Can they forecast loss on another cell tested under the same conditions? Keep measured and simulated evidence separate.

1. Open a fresh Python runtime with a T4 if available. Save a personal copy before running from GitHub. Run all cells. The first cells fetch scientific revision `48d2ec8d846674e1b82602b6672683035d0086b5` and verify the Figshare archive during loading. A cached `eis-v5.zip` must match the pinned size and SHA-256. The notebook needs no Drive mount or GitHub credentials.
2. Confirm the reported training device. PyTorch uses CUDA when available. PyBaMM and bounded least squares use the CPU. Seeds are fixed. Floating-point and solver differences are possible across runtime builds. A fresh runtime is required to reload pinned modules.
3. Save the notebook with outputs and retain the downloaded `battery-physics-results.zip` before disconnecting. The run directory printed in the last cell contains a second copy until runtime deletion. Verify the archive in a checkout with the ML extra using the command below. The verifier checks the 31 payload hashes against the enclosed manifest and recomputes scores from forecasts and individual fits. This checks internal consistency. Compare the whole ZIP digest with the run record for artifact identity.

```sh
python -m pip install -e ".[ml]"
python -m benchmarks.verify_physics_learning battery-physics-results.zip
```

For local execution also install `ipykernel`, `matplotlib` and a Jupyter client. Open the notebook in a clean directory outside the checkout. Local runs leave the ZIP in the printed directory. Each run uses a new subdirectory.

## Colab T4 verification · 2026-12-15

The Drive copy of the [browser notebook](https://github.com/mleot/Battery-Research-Harness/blob/06b437de46969a285ea890da02839ba27da55549/examples/Battery_Physics_ML.ipynb) ran on a Tesla T4 with PyTorch 2.14.1+cu130 and PyBaMM 26.12.0.0. The CLI run used the [notebook from e5c5dbc](https://github.com/mleot/Battery-Research-Harness/blob/e5c5dbcc1884a09043e32ef95dcfabe840d180b3/examples/Battery_Physics_ML.ipynb) with the same scientific revision and accelerator.

Google Colab CLI 0.8.1 executed all seven code cells. It saved the notebook with both figures and downloaded the ZIP. The runner released its named runtime, and a separate session check confirmed zero active assignments. The [CLI results](evidence/physics-learning-cli.json) matched the browser T4 run exactly for the six mean RMSEs and 16 pooled median log errors.

Reloading the 18 GRU checkpoints on CPU reproduced the saved retention forecasts within 0.000001 in fractional retention. Replaying the linear tangent and both neural surrogates at the recorded solutions reproduced all 96 corresponding trial voltage RMSEs within 0.00000001 V. Across all four methods, 36 of 64 fits reached a bound despite convergence. The rerun checks the execution path using the same data and seeds.

The archive verifier checked all 31 files and reconstructed the six cell-level score sets and 64 fits. The parameter draws and currents were identical to the CPU run. All measured RMSE means agreed to three decimal places and all median log errors agreed to five. No fit or individual start failed. The same direct fits reached parameter bounds with DFN observations.

| Timed work | Local CPU, seconds | Browser T4, seconds | CLI T4, seconds |
| --- | ---: | ---: | ---: |
| Six aging folds including archive read | 25.04 | 19.10 | 14.18 |
| SPMe training data | 37.53 | 124.46 | 114.29 |
| Voltage network training | 0.43 | 1.25 | 1.42 |
| Jacobian network training | 2.36 | 6.14 | 5.35 |
| Full inverse study including data, training and fitting | 120.73 | 402.94 | 368.93 |

These timings exclude environment setup and downloads. PyBaMM and the inverse fitting loop use the host CPU on both machines. Retain the local CPU for this small inverse study. For a larger GPU experiment, cache the solver trajectories and measure training separately before scaling up.

## Measured forecasting

Adapt the recurrent model and soft constraints from [SAGE, P004](https://www.mdpi.com/2227-7390/14/23/4424) to the [cycle-resolved impedance study, P003](https://www.nature.com/articles/s41597-026-08948-9). The [v5 Figshare CSV release](https://doi.org/10.6084/m9.figshare.32578461.v5) contains six BAK N18650CNP cells under a single protocol. The adapter reads the 400-cycle summary and 62 complex points per spectrum from each cell. It retains signed imaginary impedance in ohms. Use the measured frequency grid, including its last point above 50 kHz. The code downloads data from its source. Raw files are excluded from Git.

Each fold holds out a cell. Feature inputs are IR, maximum temperature and the real and imaginary spectra, centered on each cell’s first 16 cycles and standardized with training cells only. A 16-cycle history ending at t predicts retention at t + 20 for t = 16 through 380. Retention is discharge Ah divided by that cell's first 16-cycle mean Ah. This leaves 365 overlapping forecasts per cell. Treat cells as replicates.

| CPU method | Uses latest capacity | Mean cell RMSE, percentage points | Upward steps above 0.05 pp |
| --- | --- | ---: | ---: |
| Training cells’ mean loss added to current measurement as a signed change | Yes | 0.220 | 2.24% |
| GRU with nonnegative loss head | Yes | 0.331 | 1.47% |
| Persistence | Yes | 1.080 | 1.47% |
| Training cells’ mean retention at target cycle | No | 1.589 | 0.92% |
| GRU | No | 1.938 | 13.00% |
| GRU with tolerance and curvature penalties | No | 2.032 | 6.23% |

Regularization reduced rises and increased error. Persistence motivated the added mean-loss and fade GRU comparisons after an initial look at the folds. These exploratory models need confirmation on independent cells. The mean-loss baseline needs historical cells observed at the same cycle indices. The nonnegative head constrains each predicted loss relative to today's observation. Adjacent predictions can still increase. No cross-chemistry or lifetime inference is supported.

## Synthetic inverse problem

Inspired by [Artiphy, P001](https://arxiv.org/abs/2609.10341v2) and the library’s proposed R001. Use the repository’s four log ratios in Chen2020 and 81 prescribed current knots. A neural network conditions per-time quadratic and cubic coefficients on the current waveform. The basis uses log radius and the change in log diffusion time, `2 q_R − q_D`, separately by electrode. A nominal SPMe solve supplies voltage and its tangent at each profile. Terms of degree two and higher preserve both exactly at the origin. Voltage training and derivative training share initialization, architecture, draws, anchors and optimizer. The latter adds 0.04 times mean squared log-coordinate derivative error in mV units.

Use 24 independent draws at each of four amplitudes in both families. Evaluate 0.90 between 0.85 and 0.95 using four new draws per family. Each held-out recipe costs one nominal sensitivity solve. The inverse observations use the same noise realization for SPMe and DFN at each draw. Each of four methods gets the same two starts and bounds. Report pooled median absolute log error over four coordinates and four paired draws per row.

| CPU current and observation model | Tangent | Voltage | Voltage + Jacobian | Direct SPMe |
| --- | ---: | ---: | ---: | ---: |
| Pulse, SPMe | 0.10046 | 0.01966 | 0.03176 | 0.00970 |
| Wave, SPMe | 0.02797 | 0.00952 | 0.00955 | 0.00951 |
| Pulse, DFN | 0.13936 | 0.11473 | 0.13331 | 0.13402 |
| Wave, DFN | 0.07649 | 0.05795 | 0.06074 | 0.07296 |

All 64 fits converged, including all starts. All eight direct SPMe fits on DFN observations reached a bound. Five of eight voltage-trained fits on DFN observations also hit bounds. The Jacobian loss did not improve median parameter error. Keep direct SPMe as a reference and investigate model discrepancy before interpreting recovered parameters. These tests cover interpolation with known profile families. The [original transfer criterion](modeling.md) remains unmet. The full concentration-dependent Artiphy model is outside this four-parameter study.

## Acceptance and decisions

| Check | Evidence or decision |
| --- | --- |
| Prevent holdout and future leakage | [Tests](../tests/test_modeling_physics_learning.py) perturb future features and labels, check the forecast origin and denominator, and reject reused amplitudes. |
| Protect physical invariants | Regression tests check EIS ordering and signs, nominal voltage and tangent, numerical derivatives, monotonicity tolerance and nonnegative fade. Current conversion stays at the existing PyBaMM boundary. |
| Keep both studies auditable | [Runner](../benchmarks/physics_learning.py) records fold identities, predictions, normalization, weights, timings, noisy targets and all solver attempts. [Verifier](../benchmarks/verify_physics_learning.py) reads arrays without loading pickled weights. |
| Limit interpretation | Choose the cell-level mean loss baseline under this protocol. Retain the inverse failures and bound diagnostics. No release of these models for field inference. |
