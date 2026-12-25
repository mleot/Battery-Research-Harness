# SNL LFP aging capacity fade

This report extends the public Battery Archive sample beyond the recorded
cycles 1–3 capacity check. It prepares the pinned BEEP file, scores discharge
capacity on the available cycles, and runs `capacity_trend` on comparable
series.

[Preger et al. (2020)](https://doi.org/10.1149/1945-7111/abae37) describe
the Sandia experiment. The data are from
[Battery Archive](https://www.batteryarchive.org/snl_study.html) via
[the public BEEP sample](remote-dataset-sourcing.md#public-sample).
These results describe one cell under the recorded protocol.

The [capacity method](cycle-capacity.md) integrates charging-positive current.
[`capacity_trend`](modeling.md) reports slope, residual RMSE, and
final-to-initial retention for comparable discharge currents. Rate sweeps are
not valid trend inputs.

## Generate a report

Install the simulation extra, Pillow, and `rsvg-convert`. Choose an empty
output directory. A missing or digest-mismatched download stops the report.

```sh
python -m pip install -e ".[simulation]" Pillow
python -m battery.tools.aging_report examples/generated/archive-cache examples/generated/snl-lfp-aging --counter-differences
```

The command writes `report.json`, `report.md`, SVG figures, and phone-preview
JPEGs. The optional flag also writes a local `counter-differences.csv`
with cycle index, family and integrated capacity minus counter maximum for
each of the 4,531 trend observations. Keep this file, the source CSV and
cache private. The packet reports only aggregate counter comparisons.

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

Of 4,550 cycle indices, 4,541 have measurable charge and discharge under
these settings. Count a discharge run whenever current crosses below
−0.001 A within an index, including an active first sample. Ten indices
contain two runs and are plotted separately. Of the single-run records,
54 have mean discharge magnitude below 0.8 A and belong to the nominal
0.55 A capacity checks. The other 4,477 belong to nominal 1C aging.
The two primary fits use their original cycle indices. A combined fit
returns `incomparable_cycles`.

## Sensitivity to the endpoint and the capacity method

The final loaded sample of cycle 2186 is 3.086 V, compared with at most
1.999 V for the other 1C records. Its integrated 0.751683 Ah may reflect a
partial discharge. The cause is unknown. Keep the point in the primary
fit and avoid interpreting it as sudden degradation. A post hoc
`capacity_trend` fit omitting only 2186 changes residual RMSE much more
than the slope.

| 1C fit | Records | Slope (Ah/cycle) | Residual RMSE (Ah) |
| --- | ---: | ---: | ---: |
| Primary | 4,477 | −1.92828722e−5 | 0.00386256 |
| Without 2186 | 4,476 | −1.92854680e−5 | 0.00198435 |

The instrument comparison takes the maximum of `discharging_capacity_ah`
within each eligible cycle and uses the same endpoints for retention.
Every integrated 1C capacity was lower than the counter maximum. Every
integrated check capacity was higher. Neither method provides ground truth.

| Family | Median integrated minus counter (Ah) | Integrated retention | Counter retention |
| --- | ---: | ---: | ---: |
| 1C aging | −0.01826145 | 0.913479 | 0.914811 |
| Capacity checks | +0.00427731 | 0.919908 | 0.919417 |

Sparse sampling near current changes can explain much of this offset.
No step index is available. In cycle 5 the current changes from 0 to
−1.1 A across 120.009 s. Linear interpolation gives 0.01833 Ah while the
counter increases by 0.036 Ah. In cycle 1 a transition from −0.55 A to
rest across 60.027 s contributes 0.00459 Ah while the counter stays flat.
The 601 s limit also permits long intervals at transitions, including a
600.012 s discharge-to-rest interval in cycle 4, one of the ten two-run
indices excluded from both trends.

## Figures

| Figure | Phone preview | Content |
| --- | --- | --- |
| 1 | `fig01-discharge-capacity.jpg` | Discharge capacity [Ah] versus cycle index |
| 2 | `fig02-aging-capacity-trend.jpg` | 1C aging capacity and the `capacity_trend` fit |
| 3 | `fig03-check-capacity-trend.jpg` | Capacity-check capacity and the `capacity_trend` fit |
