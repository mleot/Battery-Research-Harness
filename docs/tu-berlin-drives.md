# TU Berlin drive-cycle figures

This note records the inspectable figure snapshot for the eight held-out
LG M50LT drives. The scientific scores remain in
[`drive-cycles.md`](drive-cycles.md) and
[`evidence/drive-cycles.json`](evidence/drive-cycles.json).

The snapshot lives in
[the illustrated report](evidence/tu-berlin-drives/report.md). Each held-out
drive has a measured-current figure, a measured-versus-modeled voltage
overlay, and a residual figure. Nominal SPMe is the dashed orange trace.
The frozen dynamic correction is the dotted blue trace. Measured voltage
is solid black.

Measurements come from Jiaqi Yao, [Lithium-Ion Battery Drive Cycle Dataset](https://doi.org/10.14279/depositonce-21133),
Technische Universität Berlin (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The JSON includes 300 s of measured current and voltage per drive with
time shifted to start at zero. The figures add predictions and residuals.
The complete CSV files remain in the source archive.

Replay uses the frozen NMC063 coefficients. Measured voltage is used only
to score and plot. HWFET and US06 are plotted on the recorded diagnostic
path that ordinary holdout prediction refuses, because their peak current
exceeds the training maximum.

Use the [verified cache](drive-cycles.md#reproduce) or add `--download` on
first use. The default output is `examples/generated/tu-berlin-figures/`.
To repeat the run, give an unused output directory after the cache path.

```sh
python -m pip install -e '.[simulation]'
export OMP_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
python -m benchmarks.drive_cycle_report examples/generated/tu-berlin
```

Without `--download`, a missing cache file stops the report. The command does not substitute a
synthetic trace.

The measured samples and gate decisions should match exactly. Solver noise
can change the last digits of a prediction or the rounding of a plotted
coordinate. Replay checks every recorded error metric within 0.00001 mV.
