# SNL LFP aging capacity fade

[Preger et al. (2020)](https://doi.org/10.1149/1945-7111/abae37) describe the Sandia experiment. The [Battery Archive](https://www.batteryarchive.org/snl_study.html) data came through the pinned BEEP sample.

## Short review

This packet records discharge capacity and `capacity_trend` on the public Sandia 18650 LFP Battery Archive sample. Cycles 1–3 used the recorded `maximum_gap_s=60.1` check. The fade scores used `maximum_gap_s=601` on every recorded cycle.

- Cycles 1–3 discharge capacity: **1.034083, 1.036486, 1.037150 Ah**
- These match the recorded 6-decimal values.
- Usable cycles: **4541 of 4550**
- 1C aging slope: **-1.928287e-05 Ah/cycle**
- 1C aging retention: **0.913479**
- 1C aging residual RMSE: **0.003863 Ah**
- Capacity-check slope: **-1.917604e-05 Ah/cycle**
- Capacity-check retention: **0.919908**
- Capacity-check residual RMSE: **0.002712 Ah**

These are integrated estimates for one cell. Cycle 2186 has an atypical endpoint and may be a partial discharge. The last loaded sample alone cannot establish sudden loss. Absolute capacity also depends on how transitions between recorded samples are integrated.

Black is 1C aging. Red is the 0.55 A capacity check. Blue marks a Cycle_Index that contains two discharges.

![Discharge capacity versus cycle](fig01-discharge-capacity.jpg)

Figure 1. Discharge capacity [Ah] versus cycle index. Black is 1C aging, red is the 0.55 A capacity check, and blue is a Cycle_Index that contains two discharges.

The 1C aging trend is the fade result on comparable aging cycles.

![1C aging capacity_trend](fig02-aging-capacity-trend.jpg)

Figure 2. 1C aging capacity_trend. Discharge capacity [Ah] versus cycle index for 1C aging cycles. The dashed blue line is the capacity_trend fit.

## Full review

The figures below use the recorded data. [Reproduction instructions](../../snl-lfp-aging.md) include the optional per-cycle comparison.

This packet is the inspectable reading copy of one SNL LFP aging-capacity run on the pinned public BEEP file.

## What ran

1. **Prepare sample.** Verified the cached Parquet SHA-256 for the pinned public BEEP revision. The source CSV digest is checked during initial import.
2. **Score capacity.** Called analyze_cycle_capacity with the aging lens on every recorded cycle and maximum_gap_s=601.
3. **Compare cycles 1-3.** Repeated cycles 1-3 with the recorded public-example setting maximum_gap_s=60.1.
4. **Fit capacity_trend.** Ran capacity_trend on comparable 1C aging cycles and on comparable 0.55 A capacity-check cycles.

## What the scores mean

- Cycles 1–3 discharge capacity: 1.034083, 1.036486, 1.037150 Ah.
- Recorded cycles 1–3 discharge capacity: 1.034083, 1.036486, 1.037150 Ah.
- The new cycles 1–3 scores match the recorded 6-decimal values.
- Usable cycles: 4541 of 4550.
- 1C aging cycles in the trend: 4477.
- 1C aging slope: -1.928287e-05 Ah/cycle.
- 1C aging retention: 0.913479.
- 1C aging residual RMSE: 0.003863 Ah.
- Capacity-check cycles in the trend: 54.
- Capacity-check slope: -1.917604e-05 Ah/cycle.
- Capacity-check retention: 0.919908.
- Capacity-check residual RMSE: 0.002712 Ah.
- Mixed-rate capacity_trend: incomparable_cycles.

Retention is final-to-initial discharge capacity on the cycles that entered that trend. A negative slope is capacity loss in Ah per cycle.

## Diagnostics and fallbacks

- The 1C fit includes cycle 2186 at 0.751683 Ah. Its last loaded voltage is 3.086 V. All other included 1C records end at or below 1.999 V. The cause is unknown.
- In a post hoc sensitivity check omitting that one observation, the 4,476 remaining 1C records give a slope of −1.92854680e−05 Ah/cycle and residual RMSE of 0.00198435 Ah.
- Comparing with the maximum discharge counter within each matched cycle gives median integrated minus counter differences of −0.01826145 Ah at 1C and +0.00427731 Ah for checks. Counter retentions are 0.914811 and 0.919417 respectively. The two estimates share the same source and neither provides ground truth.
- Mixed-rate `capacity_trend` returned `incomparable_cycles`.

## Figures

Start with every usable discharge capacity against cycle index. The horizontal axis is cycle index. The vertical axis is discharge capacity in Ah.

![Discharge capacity versus cycle](fig01-discharge-capacity.jpg)

Figure 1. Discharge capacity [Ah] versus cycle index. Black is 1C aging, red is the 0.55 A capacity check, and blue is a Cycle_Index that contains two discharges.

Units: cycle, Ah.

What to notice: The 1C aging trace declines across the recorded cycles. The capacity-check markers sit on the same fade. The two-discharge points sit near 2 Ah.

The 1C aging trend plots the comparable aging series and the fitted line.

![1C aging capacity_trend](fig02-aging-capacity-trend.jpg)

Figure 2. 1C aging capacity_trend. Discharge capacity [Ah] versus cycle index for 1C aging cycles. The dashed blue line is the capacity_trend fit.

Units: cycle, Ah.

What to notice: The dashed fit follows the declining 1C series. The recorded slope is -1.928287e-05 Ah/cycle and the recorded retention is 0.913479.

The capacity-check trend is the same family as recorded cycles 1–3.

![Capacity-check capacity_trend](fig03-check-capacity-trend.jpg)

Figure 3. Capacity-check capacity_trend. Discharge capacity [Ah] versus cycle index for 0.55 A capacity-check cycles. The dashed blue line is the capacity_trend fit.

Units: cycle, Ah.

What to notice: The check series also declines. The recorded slope is -1.917604e-05 Ah/cycle and the recorded retention is 0.919908.

## What the figures together show

Figure 1 shows the discharge capacity integrated from measured current across the usable cycles. Figures 2 and 3 are the two comparable `capacity_trend` fits. The mixed 0.55 A and 1C series was not a valid trend input.

## Applicability and exclusions

- Sandia 18650 LFP cycling at 15 °C from the pinned public BEEP file.
- Aging capacity requires an observed charge and discharge inside the cycle.
- capacity_trend uses comparable discharge-current magnitudes.
- The measured CSV stays out of Git.
- capacity_trend is not fitted to mixed 0.55 A and 1C cycles.
- Cycle_Index values that integrate two discharges stay off the 1C trend.
- Unavailable cycles stay in the score table and off the trend fits.

## Provenance

- Dataset: `battery-archive-snl-lfp` revision 1
- Cell: `SNL_18650_LFP_15C_0-100_0.5-1C_a`
- Source SHA-256: `0c9cfabb3146173fa4c6d41690cf68f55fdbf3d6a5c8ea7d6c825e9b1812c1df`
- Rows: 465885
- Code revision recorded by the snapshot: `13e8f8c9110c1504ef7727c4f3be9e2f08f482c7`
- Score record: the copied `report.md` and `report.json` in this packet

The copied report is the score source. Per-cycle scores stay in `report.json`.
