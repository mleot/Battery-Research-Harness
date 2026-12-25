# Comparing training strategies on the same battery drives

[Read the illustrated results](evidence/matched-spme/README.md) or open the interactive study locally. The saved viewer uses Python's standard library. It needs no training environment or network connection. Choose a new output path.

```sh
python -m benchmarks.matched_viewer docs/evidence/matched-spme/viewer.json.gz matched.html
```

Open `matched.html`. Start with Pulse 01 and scrub the 600 s drive. Positive current charges the cell. Toggle the linear electrolyte baseline and inspect the residual in mV. Changing the operator changes the electrolyte correction while the two electrode surfaces follow the same physical trajectory. Follow the 36 causal inputs to the 60 predicted concentrations and then to voltage. The viewer shows one salt probe. The score covers the whole field.

In training, select an update, then switch between loss values, gradient norms and weights. Opposing gradients indicate objectives pulling in different directions before weighting or projection. A hard constraint has no independent loss gradient. Voltage and voltage increments use a local approximation during optimization. All reported voltage errors use the full nonlinear equation. See [training details](training-lab.md) and [the architecture guide](operator-families.md).

The comparison considers voltage and salt jointly. Try adding parameter count, training time, peak error or inventory drift as a third quantity to minimize. A point qualifies when no other point is as good on every chosen quantity and better on at least one. The options show trade-offs, without fitting another model. Timing depends on CPU load. Inventory is constrained by construction and its tiny residuals mostly reflect numerical precision. Neither signal establishes superior physical fidelity.

## Repeat on CPU

Install the ML extra. Use an empty directory for each new study. Retain the same labeled archive for all seeds. The generation command is necessary only for a new archive.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
D=examples/generated
python -m benchmarks.spme_data "$D/spme-voltage"
for seed in 113 127 139
do
  python -m benchmarks.training_lab "$D/spme-voltage" "$D/cross-full-$seed" \
    --preset cross --seed "$seed" --steps 200 --labels 8 --width 48 \
    --flux 0.1 --voltage-slope 0.1
done
python -m benchmarks.matched_inspector "$D/spme-voltage" \
  "$D/cross-full-113" "$D/cross-full-127" "$D/cross-full-139" \
  --fresh-controls --out "$D/matched"
```

Open `$D/matched/index.html`. Omit `--fresh-controls` for replay without retraining. The inspector requires all eight architectures and six methods at three distinct seeds, identical split and source fingerprints, and the five named objectives. It samples the first validation, pulse, chirp and constant examples. Selection uses all validation drives.

The optional fresh comparison is specific to the recipe above. It trains four linear arms per seed and checks the fixed and annealed tensors against the selected runs before solving new reference drives. It rejects reused currents and common virtual baselines. Single-source arms receive only the relevant loss terms. The data-only fit still uses the physical state solver and structured correction. Data and physics each have their own sampling budget. Paired fits share updates and initialization, not FLOPs. Results are exploratory and limited to one cell model. No calibrated fallback threshold or production predictor changes.

`report.json` stores aggregate scores, training settings and provenance. The optional `controls/report.json` contains per-drive scores. `viewer.json.gz` carries the four example traces and gradient histories. Numerical comparisons should use the tensors and scores. The archive digests include timing metadata and can change on an identical numerical rerun. Rebuilding synthetic labels on a different PyBaMM version can change the numerical experiment.
