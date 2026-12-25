# TU Berlin drive-cycle figures

This note records the inspectable figure snapshot for the eight held-out
LG M50LT drives. The scientific scores remain in
[`drive-cycles.md`](drive-cycles.md) and
[`evidence/drive-cycles.json`](evidence/drive-cycles.json).

The snapshot lives in
[`evidence/tu-berlin-drives/`](evidence/tu-berlin-drives/). Each held-out
drive has a measured-current figure, a measured-versus-modeled voltage
overlay, and a residual figure. Nominal SPMe is the dashed orange trace.
The frozen dynamic correction is the dotted blue trace. Measured voltage
is solid black.

Replay uses the frozen NMC063 coefficients. Measured voltage is used only
to score and plot. HWFET and US06 are plotted on the recorded diagnostic
path that ordinary holdout prediction refuses, because their peak current
exceeds the training maximum.

```sh
python -m pip install -e '.[simulation]'
export OMP_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
python -m benchmarks.drive_cycle_report examples/generated/tu-berlin
```

A missing cache file stops the report. The command does not substitute a
synthetic trace.
