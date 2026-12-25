# SNL LFP aging capacity fade

This report extends the public Battery Archive sample beyond the recorded
cycles 1–3 capacity check. It prepares the pinned BEEP file, scores discharge
capacity on the available cycles, and runs `capacity_trend` on comparable
series.

The [capacity method](cycle-capacity.md) integrates charging-positive current.
[`capacity_trend`](modeling.md) reports slope, residual RMSE, and
final-to-initial retention for comparable discharge currents. Rate sweeps are
not valid trend inputs.

## Generate a report

Install the simulation extra, Pillow, and `rsvg-convert`. Choose an empty
output directory. A missing or digest-mismatched download stops the report.

```sh
python -m pip install -e ".[simulation]"
python -m battery.tools.aging_report examples/generated/archive-cache examples/generated/snl-lfp-aging
```

The command writes `report.json`, `report.md`, SVG figures, and phone-preview
JPEGs. Measured CSV and cache files stay out of Git.

A committed snapshot is in
[`docs/evidence/snl-lfp-aging/`](evidence/snl-lfp-aging/).
Review that snapshot by opening the JPEG figures and the recorded scores.
Figure style follows the [figure guidance](figure-guidance.md).

## Method settings

The public example uses `maximum_gap_s=60.1` for the densely sampled first
cycles. Later aging cycles are logged at about 120 s, with a rest of about
600 s after the constant-voltage charge. This report therefore uses an
explicit `maximum_gap_s=601` so those recorded rests do not reject the cycle.
The capacity-method default of 60 s stays unchanged.

Cycles 1–3 are scored again with the recorded 60.1 s setting and compared
with the published 1.034083, 1.036486, and 1.037150 Ah values.

`capacity_trend` is fitted twice:

- 1C aging cycles, after leaving out Cycle_Index values that integrate two
  discharges
- 0.55 A capacity-check cycles, the same family as recorded cycles 1–3

A mixed 0.55 A and 1C series is recorded as `incomparable_cycles`.

## Figures

| Figure | Phone preview | Content |
| --- | --- | --- |
| 1 | `fig01-discharge-capacity.jpg` | Discharge capacity [Ah] versus cycle index |
| 2 | `fig02-aging-capacity-trend.jpg` | 1C aging capacity and the `capacity_trend` fit |
| 3 | `fig03-check-capacity-trend.jpg` | Capacity-check capacity and the `capacity_trend` fit |
