# Prediction run report

This is the first user-facing report path for a modeling prediction. It runs
one synthetic Chen2020 SPMe trajectory with `predict_cell`, solves the same
recipe with DFN as a model reference, and writes a journal-style figure set
with provenance.

The packaged currents from `examples/prediction.json` start at zero and ramp
to −1 A at 15 s. The final full-load knot is at 900 s, followed by a linear
ramp back to zero at 915 s. Initial SOC is 40% and temperature 25 °C. The published
example request uses learned `corrected` mode. This report path uses physics
`spme`, the serving default, so it runs with the simulation extra alone.

No catalog dataset is read. No measured cell voltage is used. DFN residuals
are model-to-model differences.

## Generate a report

Install the simulation extra. Choose an empty output directory.

```sh
python -m pip install -e ".[simulation]"
export PYBAMM_DISABLE_TELEMETRY=true
python -m battery.tools.run_report examples/generated/spme-prediction-report
```

The command writes `report.json`, `report.md`, and up to six SVG figures.
Each result includes both solver statuses. A failed solver leaves the current
plot and any valid single-model trajectories. The report scores paired
voltages even when concentrations are unavailable and explains each missing
figure. The report caller draws the plots from the returned trajectories.

A committed snapshot of one such run is in
[`docs/evidence/spme-chen2020-prediction/`](evidence/spme-chen2020-prediction/).
Regenerating the report records new analysis identifiers. Use
`--code-revision` to supply a revision explicitly. Otherwise the report uses
the package checkout’s Git HEAD, or the installed package version outside a checkout.
The historical snapshot calls 900 s the end of discharge. New reports distinguish
that last full-load knot from the end of the ramp at 915 s. Voltage scores
should match the snapshot when the pinned PyBaMM solver is unchanged.

## Figures

| Figure | File | Content |
| --- | --- | --- |
| 1 | `fig01-protocol-current.svg` | Charging-positive current (A) versus time (s) |
| 2 | `fig02-voltage-overlay.svg` | SPMe and DFN terminal voltage (V) versus time (s) |
| 3 | `fig03-voltage-residual.svg` | `1000 × (V_SPMe − V_DFN)` in mV versus time (s) |
| 4 | `fig04-residual-histogram.svg` | Residual distribution in mV |
| 5 | `fig05-concentration-end-discharge.svg` | Five concentration fields (mol/m³) at 900 s under −1 A load |
| 6 | `fig06-concentration-region-means.svg` | Region-mean concentration (mol/m³) versus time (s) |

Each figure spec in `report.json` carries a caption, axis units, and an
applicability note. SPMe particle-surface concentrations are through-thickness
averages, so those profiles are flat. DFN shows the electrode-thickness
gradient.

## Narrative skill

[`skills/prediction-run-report/SKILL.md`](../skills/prediction-run-report/SKILL.md)
tells an agent how to write the narrative from the report package. The agent
quotes numbers from `report.json` and cites only figures marked `produced`.
A claim for a figure that was not produced is refused.
