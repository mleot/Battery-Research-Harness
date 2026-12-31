# Battery Research

A Python platform for battery measurements, electrochemical analysis, and reproducible workflows. Scientific code runs directly from Python. The tool and MCP interfaces sit above it so clients and agents can be replaced independently.

[Research index](docs/research-index.md) · [Citing research and API examples](docs/research.md) · [BibTeX](docs/research.bib)

## Repository layout

| Path | Responsibility |
| --- | --- |
| `battery/domain/` | Cell design and specimen metadata, protocols, test runs, dataset references, segments, parameters, and provenance |
| `battery/data/` | Storage interfaces, measurement validation, and BDF, Parquet, and PyBaMM adapters |
| `battery/science/` | Composable segmentation and electrochemical analysis |
| `battery/simulation/` | Models, parameter sets, solvers, and sensitivity analysis |
| `battery/ml/` | Dataset preparation, neural operators, and training |
| `battery/tools/` | Typed tool contracts, applicability checks, handlers, and MCP transport |
| `battery/workflows/` | Workflow graphs, execution, and provenance |
| `tests/`, `benchmarks/`, `examples/` | Automated checks, benchmark cases, and usage examples |

See the [class shape draft](docs/class-shapes.md) for the proposed contracts and how they connect across layers.

## Local setup

Requires Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import battery"
```

## Repository quality

Open **Actions → Quality → Summary** for the [change review](docs/review-framework.md#reading-the-automatic-review) on each PR and push to main. Download the review artifact for Markdown and JSON.

See the [engineering rules](docs/engineering-rules.md) for local checks, CI, and import boundaries.

For pull requests, use the [review framework](docs/review-framework.md) and [PR template](.github/pull_request_template.md) to record intent, evidence, and decisions.

## Local cycling data

Generate and verify the synthetic dataset from the repository root after installation.

```sh
python -m examples.synthetic_cycling examples/generated/synthetic-pulse
```

The generator writes a new directory containing `catalog.json` and `cycling.parquet`. The fixture
contains 301 rows with six channels over 30 seconds at 10 Hz. It uses a single-RC equivalent circuit
with a 5 s rest, a 15 s discharge pulse at −1.5 A, and a 10 s relaxation. The expected 10 s resistance
is approximately 44.79 mΩ. The file is synthetic and requires no account, external download, or
laboratory data. Generated fixtures are ignored by Git.

```python
from pathlib import Path

from battery.data.adapters.parquet import LocalParquetRepository
from battery.domain.segment import DataSegment

repo = LocalParquetRepository(Path("examples/generated/synthetic-pulse"))
dataset = repo.get_dataset("synthetic-pulse", revision=1)
repo.verify_dataset(dataset)
pulse = DataSegment(
    segment_id="first-pulse",
    dataset=dataset,
    kind="pulse",
    start_row=50,
    stop_row_exclusive=200,
)
rows = repo.scan_segment(pulse).collect()
```

The repository reads a catalog snapshot with exact dataset, design, and protocol revisions.
Artifact paths are relative to the catalog directory. Keep published artifacts immutable so row
positions and content digests remain stable. A cycling scan checks the column schema and keeps
reading lazy. Verify a dataset explicitly when checking the file digest, actual row count, and
required measurement values.

The internal `cycling.v1` schema uses the BDF machine-readable names for time, voltage, and
current. All three columns must be Float64. Current is charging-positive. Verification checks finite
measurements and non-negative, non-decreasing elapsed time. An adapter must establish the current
convention before writing canonical data. [Battery Data Format specification](https://batterydataalliance.energy/specification)

## Multi-cell benchmark database

Generate the benchmark from the repository root.

```sh
python -m examples.synthetic_database examples/generated/synthetic-database
```

The default suite uses 24 synthetic cells across three designs and six batches. Each cell has
one independently addressable Parquet dataset per protocol. All datasets are marked simulated.

| Protocol | Fixture per cell |
| --- | --- |
| HPPC-style pulse | A 15 s discharge pulse at 10 Hz with surrounding rest and predicted DCR at 0.1, 1, and 10 s |
| Rate capability | Three charge/discharge cycles with discharge at 0.5C, 1C, and 2C and known delivered charge |
| Cycle aging | Forty 1C discharges with modeled capacity fade, intervening charge and rest, and cumulative charge channels |
| Impedance | Sixty-two frequencies from 0.01 Hz to 10 kHz, including the RC corner, with real and imaginary impedance |

Each file links a specimen and a specific protocol revision through `catalog.json`. Use
`repo.list_datasets(cell_id="suite-cell-1-01", protocol_family="aging")` to select datasets
without reading the measurements. `expected.csv` stores reference values keyed by dataset ID,
with cycle and measurement time where applicable. These targets are generated by the fixture
model and support numerical checks against pulse voltage and current integration.

The model varies capacity, circuit parameters, and fade across designs and specimens. Ambient
temperature stays at 25 °C. Capacity reductions with rate and cycling are prescribed by the
generator. Impedance columns use the BDF field names for frequency and complex impedance.
[BDF Ontology](https://battery-data-alliance.github.io/battery-data-format-ontology/battery-data-format.html)

## Measured protocols and tests

Given a local copy of the [Battery Data Alliance v0.2.0 release](https://zenodo.org/records/22230066),
build the complete measured catalog.

```sh
python -m examples.bda_starter /path/to/bda-canonical/0.2.0 examples/generated/bda-protocol-catalog --all
```

The catalog separates three things.

- **Protocol** describes an intended recipe and its revision, including the test family, published
  conditions, and a source reference. These are descriptive recipes.
- **Test run** records an archived execution of an exact recipe revision. Fields such as specimen,
  instrument identity, channel, and run timing are optional for archival imports.
- **Dataset revision** points to the measured artifact produced by that run. The importer verifies
  each source SHA-256 and row count, preserves sample order and source channels, and writes
  Parquet to a directory named for the protocol family.

| Measured test family | Runs |
| --- | ---: |
| GITT | 3 |
| Pseudo-open-circuit voltage | 2 |
| HPPC | 1 |
| Rate capability | 1 |
| Direct-current internal resistance | 1 |
| Pulse | 1 |
| C/30 slow cycling | 1 |
| Coin-cell cycling with unspecified recipe | 1 |

```python
from pathlib import Path

from battery.data.adapters.parquet import LocalParquetRepository

repo = LocalParquetRepository(Path("examples/generated/bda-protocol-catalog"))
for recipe in repo.list_protocols(family="gitt"):
    for run in repo.list_test_runs(protocol=recipe):
        (dataset,) = repo.list_datasets(test_run_id=run.run_id)
        print(recipe.name, run.run_id, dataset.storage.row_count)
```

Each run's source and derived digests, notes, release DOI, and license are in `sources.json`.
Each recipe links to the source manifest. The measured release covers cycling and characterization
time series. The synthetic suite also provides aging and impedance data with reference answers.
Omit `--all` to import just the rate and HPPC starter files.

## On-demand MCP dataset sourcing

[Enable BDA Faraday](docs/remote-dataset-sourcing.md) or
[Battery Archive](docs/remote-dataset-sourcing.md#battery-archive) alongside a local catalog,
prepare its exact revision, or fetch it on the first exact cycle-capacity request. A verified
cache supports subsequent offline analysis.

## Measurement and workflow checks

Run the [cycle capacity checks](docs/cycle-capacity.md) for both aging and rate-capability use
cases. The capacity tool reports charge and discharge Ah by cycle, with measured discharge current
and an optional C-rate for rate tests.

The [workflow tests](tests/test_workflows.py) exercise compilation and execution with DCR
and capacity. The [modeling guide](docs/modeling.md) covers optional simulation, inverse
fitting and signed impedance tools.

### Prototype MCP workflows

Install the MCP extra and point the server at a catalog. Adding
`--prototype-state` enables the local, single-user POSIX stdio prototype.
The server creates a private directory for its task journal. Use a separate
directory for each catalog and client.

```sh
python -m pip install -e '.[mcp]'
python -m examples.synthetic_cycling /tmp/battery-demo-catalog
python -m battery.tools.mcp_server /tmp/battery-demo-catalog --prototype-state /tmp/battery-demo-tasks
```

- **Skills.** On protocol revision `2026-07-28`, use `server/discover`,
  `skills/list` and `skills/get`. Read the packaged `battery-dcr` instructions
  with `resources/read` and verify their SHA-256 against the manifest.
- **Tasks.** A client that declares `io.modelcontextprotocol/tasks` on a
  catalog `analyze_dcr` call receives a task handle. Poll `tasks/get` for
  the usual structured DCR result. Other clients receive the direct result.
  One worker services up to eight running and queued jobs. Cancellation stops
  queued work. A running calculation can finish after cancellation is requested.
  Terminal results survive reconnects and restarts. An interrupted job becomes
  failed on restart. Completed journal entries older than one hour are eligible
  for cleanup on the next submission.
- **Inline uploads and elicitation.** A client declaring
  `io.modelcontextprotocol/files` at tool discovery sees `analyze_uploaded_dcr`.
  Select a BDF CSV of up to 128 KiB and supply its origin. The server asks via
  a form whether positive current means charging. An affirmative answer resumes
  the original call using the SDK's sealed request state. The server validates
  the CSV and runs the existing DCR method in a temporary catalog. Results
  include the source digest in the dataset ID. Uploaded data expire at the end
  of the call. This implements the experimental inline Files draft. HTTP
  transfers and permanent dataset ingestion are outside this prototype.

The reproducible client exercise runs with
`python -m unittest discover -s tests -p test_mcp_prototype.py -v`.
The wire contracts are documented in the [Skills specification](https://skills.extensions.modelcontextprotocol.io/specification/beta/skills),
[Tasks specification](https://github.com/modelcontextprotocol/ext-tasks/blob/main/specification/2026-07-28/tasks.md),
[elicitation specification](https://modelcontextprotocol.io/specification/2026-07-28/client/elicitation),
and [Files draft](https://github.com/modelcontextprotocol/experimental-ext-file-uploads/blob/main/specification/draft/file-uploads.md).

## Modeling and ML roadmap

Track method origins and remaining attribution gaps in the [coverage audit](docs/research.md).

Use the [experiment index](docs/experiment-index.md) to identify the inputs,
learning targets, validation data and known failure cases for each study.

The [training lab](docs/training-lab.md) compares adaptive physics and data objectives.
Open an offline inspector to trace current through a learned electrolyte correction to
terminal voltage, inspect gradient conflicts and compare validation scores across seeds.

The [prediction run report](docs/prediction-run-report.md) records one synthetic Chen2020
SPMe prediction, a DFN reference solve, provenance, and a journal figure set. Figure
style follows the [figure guidance](docs/figure-guidance.md). Review the committed
snapshot by opening the phone-preview images in
[`docs/evidence/spme-chen2020-prediction/`](docs/evidence/spme-chen2020-prediction/).
Narrate that package with [`skills/prediction-run-report/SKILL.md`](skills/prediction-run-report/SKILL.md).
The [TU Berlin drive figures](docs/tu-berlin-drives.md) commit current, voltage and
residual plots for the eight held-out LG M50LT drives.

The [SNL LFP aging report](docs/snl-lfp-aging.md) scores discharge capacity on
the public Battery Archive sample and records `capacity_trend`. Review the
committed snapshot in
[`docs/evidence/snl-lfp-aging/`](docs/evidence/snl-lfp-aging/).

The [December 14 pilot](docs/briefings/2026-12-14.md) now runs end to end. See the
[modeling guide and results](docs/modeling.md) for the PyBaMM catalog, current replay,
SPM/SPMe/DFN solves, sensitivity checks, bounded fitting, CPU DeepONet training, artifact
verification and additional characterization methods.

```sh
python -m pip install -e ".[ml]"
PYBAMM_DISABLE_TELEMETRY=true python -m benchmarks.modeling examples/generated/spme-pilot
python -m benchmarks.verify_modeling examples/generated/spme-pilot
```

Choose an unused directory for generation. Use `.[simulation]` for physics without PyTorch.
The first synthetic transfer comparison missed its 10% recovery target in both directions.
Use direct SPMe for the reference fit. The saved networks are research artifacts.

The [nonlinear SPMe study](docs/nonlinear-spme.md) tests whether data or salt-balance
supervision improves internal concentrations and terminal voltage. It includes LG M50
and FZJ voltage replays. Try `python -m battery.tools.predict --transport-example | python -m battery.tools.predict --request -`.

The [anode diffusion study](docs/particle-study.md) compares data-only, physics-only
and hybrid DeepONets with 1, 10 and 100 PyBaMM profiles. Try the offline particle
predictor with `python -m battery.tools.predict --particle-example | python -m battery.tools.predict --particle -`.

The [Colab experiments](docs/physics-learning.md) compare current-conditioned SPMe
surrogates on synthetic SPMe and DFN observations and recurrent capacity forecasts
on six measured cells with cycle-resolved impedance. The [notebook](examples/Battery_Physics_ML.ipynb)
runs both studies and exports weights, predictions, fit diagnostics and checksums.

Run the same study from the [Colab CLI or Python](docs/physics-learning.md#run-from-a-terminal-or-python).
After setup, `python -m scripts.colab_study examples/generated/t4-001` requests one
T4, runs the notebook, retrieves the archive, releases the session and verifies the results.

The [DFN discrepancy study](docs/dfn-discrepancy.md) tests why SPMe estimates
reached their bounds. A first-order correction improved noisy recovery on both
profiles with direct SPMe and the two frozen Colab networks.

The [state-informed experiment](docs/state-informed.md) feeds six SPMe concentration
traces into a learned voltage correction. On unseen staircases and frequency sweeps,
the concentrations improved voltage forecasts over a masked control. The parameter
recovery comparison missed the 10% target.

The [joint DFN study](docs/joint-dfn.md) adds sensitivity weighting and reconstructs
100 through-thickness concentration values per sample. Spatial error fell by
88.6–93.6% against SPMe at fitted parameters on synthetic tests. Parameter recovery
missed the target. The study includes a CLI and an offline profile explorer.

The [synthetic SEI pilot](docs/evidence/accelerated-inference/README.md) compares
five full SPMe anchors against 20 resolved cycles. A neural posterior estimates
solvent diffusivity from terminal voltage. It missed the two-direction recovery
target. Run `python -m benchmarks.accelerated_inference build/aging` with the ML
extra to compare against least squares and Bayesian quadrature on CPU.

The [conservative reconstruction and feedback study](docs/conservative-feedback.md)
adds [selectable checks](examples/transfer.json) for lithium balance, interfaces,
operating conditions and optional electrolyte feedback. Feedback passed the synthetic
comparison at 75% initial SOC and failed at 40%. It stays off by default.
Use `python -m benchmarks.transfer --help` for simulation controls and
`python -m benchmarks.review_joint --help` to re-score saved inverse fits.

[Multi-condition prediction and live coupling](docs/coupled-ensemble.md) ships two
trained ensembles, calibrated voltage disagreement checks and automatic SPMe or
DFN fallback. The Python SDK, HTTP API, MCP tools and CLI share a
[request format](examples/prediction.json). With the simulation extra installed,
try `python -m battery.tools.predict --request examples/prediction.json`.
Physics remains the default. The evidence is synthetic.

[Solid-phase coupling, measured replay and inverse recovery](docs/solid-recovery.md)
adds `mode="solid"`, `replay_cell` and `fit_particle_radii`. On the Faraday
record, SPMe had lower voltage error than the learned modes. Use measured
replay to check local accuracy before relying on synthetic uncertainty.

[Guarded prediction interfaces](docs/guarded-predictions.md) expose the
validation-selected SPMe transport ensemble and the frozen LG M50 voltage
residual. The model card supplies ready-to-run requests for the SDK, CLI,
HTTP and MCP. Both paths leave existing prediction defaults unchanged.

[Measured LG M50 calibration](docs/measured-calibration.md) fits a capacity,
quasi-OCV and effective resistance curve from two full discharges, estimates
initial SOC from rested voltage, and tests transfer on two other cells.
[Fit a synthetic example](docs/measured-calibration.md#try-a-fit-without-measurement-files) with `--calibration-example`.
Try `python -m battery.tools.predict --calibrated-example | python -m battery.tools.predict --request -`.
The [transfer voltage figures](docs/lg-m50-transfer.md) overlay measured
cells 03 and 04 against that frozen calibration and the recorded residual.
