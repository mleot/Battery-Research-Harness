# SNL LFP aging capacity fade

This report records aging discharge capacity and capacity_trend on the public Sandia LFP Battery Archive sample.

Sandia experiment by [Preger et al. (2020)](https://doi.org/10.1149/1945-7111/abae37). Data from [Battery Archive](https://www.batteryarchive.org/snl_study.html) via the public BEEP sample.

## Review

Open the phone-preview JPEG figures in this package, read each caption and units,
and check the recorded scores. Review is inspection of those files.

## What ran

1. **Prepare sample.** Opened the pinned BEEP revision and verified its cached Parquet SHA-256. The source CSV digest is checked during initial import.
2. **Score capacity.** Called analyze_cycle_capacity with the aging lens on every recorded cycle and maximum_gap_s=601.
3. **Compare cycles 1-3.** Repeated cycles 1-3 with the recorded public-example setting maximum_gap_s=60.1.
4. **Fit capacity_trend.** Ran capacity_trend on comparable 1C aging cycles and on comparable 0.55 A capacity-check cycles.
5. **Check sensitivity.** Compared integrated capacities with within-cycle counter maxima and repeated the 1C fit without cycle 2186.

## Inputs

- source_url: `https://raw.githubusercontent.com/TRI-AMDD/beep/f2b984e4bbf54554d9514c1defc81d09ac2a3dee/tests/test_files/SNL_18650_LFP_15C_0-100_0.5-1C_a_timeseries.csv`
- dataset_id: `battery-archive-snl-lfp`
- revision: `1`
- cell_id: `SNL_18650_LFP_15C_0-100_0.5-1C_a`
- content_sha256: `0c9cfabb3146173fa4c6d41690cf68f55fdbf3d6a5c8ea7d6c825e9b1812c1df`
- row_count: `465885`
- parquet_sha256: `79e7946c298b367100991a7292bce76a7e2f5dbbf4d0f0b7d24ae1303e903f48`

## Method settings

```json
{
  "capacity_lens": "aging",
  "check_current_max_a": 0.8,
  "check_maximum_gap_s": 60.1,
  "counter_comparison": "Integrated Ah minus maximum Discharge_Capacity (Ah) in each eligible Cycle_Index.",
  "current_threshold_a": 0.001,
  "double_discharge": "Two separate runs below the negative current threshold.",
  "fade_method_version": "1.0",
  "maximum_gap_s": 601.0,
  "maximum_rate_spread_fraction": 0.02
}
```

## Diagnostics

- atypical_discharge_endpoint: Cycle 2186 ends under load at 3.086 V. The other 1C records end at or below 1.999 V. This may be a partial discharge. The cause is unknown and this point alone cannot establish sudden capacity loss.

## Results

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

## Endpoint sensitivity

Leaving out cycle 2186 gives 4476 cycles, a slope of -1.92854680e-05 Ah/cycle and residual RMSE of 0.00198435 Ah. The primary trend above includes the cycle.

## Instrument comparison

- 1C aging median integrated minus counter capacity -0.01826145 Ah, counter retention 0.914811.
- Capacity check median integrated minus counter capacity +0.00427731 Ah, counter retention 0.919417.

## Figures

### Discharge capacity versus cycle

![Discharge capacity versus cycle](fig01-discharge-capacity.jpg)

Figure 1. Discharge capacity [Ah] versus cycle index. Black is 1C aging, red is the 0.55 A capacity check, and blue is a Cycle_Index that contains two discharges.

Units: cycle, Ah.

Applicability: Public SNL 18650 LFP sample at 15 °C. Capacity uses the aging lens.

### Figure 2. 1C aging capacity_trend

![Figure 2. 1C aging capacity_trend](fig02-aging-capacity-trend.jpg)

Figure 2. 1C aging capacity_trend. Discharge capacity [Ah] versus cycle index for 1C aging cycles. The dashed blue line is the capacity_trend fit.

Units: cycle, Ah.

Applicability: Comparable discharge currents under FadeSpec version 1.0.

### Figure 3. Capacity-check capacity_trend

![Figure 3. Capacity-check capacity_trend](fig03-check-capacity-trend.jpg)

Figure 3. Capacity-check capacity_trend. Discharge capacity [Ah] versus cycle index for 0.55 A capacity-check cycles. The dashed blue line is the capacity_trend fit.

Units: cycle, Ah.

Applicability: Comparable discharge currents under FadeSpec version 1.0.

## Applicability

- Sandia 18650 LFP cycling at 15 °C from the pinned public BEEP file.
- Aging capacity requires an observed charge and discharge inside the cycle.
- capacity_trend uses comparable discharge-current magnitudes.
- Interpolating across sparse current transitions can produce rate-dependent offsets. Neither integrated capacity nor the instrument counter is an absolute reference.

## Exclusions

- The measured CSV stays out of Git.
- capacity_trend is not fitted to mixed 0.55 A and 1C cycles.
- Cycle_Index values that integrate two discharges stay off the 1C trend.
- Unavailable cycles stay in the score table and off the trend fits.

## Provenance

```json
{
  "capacity": {
    "analysis_id": "capacity-6c9e4a6ff08f",
    "code_revision": "13e8f8c9110c1504ef7727c4f3be9e2f08f482c7",
    "environment_sha256": "16d749b1f8dc435bafdd4e27aca33cfee2dad7448ace4a7cf228b1a2ebea5d63",
    "executed_at": "2026-12-25T02:47:50.314637Z",
    "input_artifacts": [],
    "input_datasets": [
      {
        "dataset_id": "battery-archive-snl-lfp",
        "modality": "cycling",
        "origin": "experimental",
        "revision": 1,
        "source": {
          "cell_id": null,
          "protocol_id": "battery-archive-snl-lfp",
          "protocol_revision": 1,
          "test_run_id": "battery-archive-snl-lfp-run",
          "upstream": {
            "cell_id": "SNL_18650_LFP_15C_0-100_0.5-1C_a",
            "content_sha256": "0c9cfabb3146173fa4c6d41690cf68f55fdbf3d6a5c8ea7d6c825e9b1812c1df",
            "format": "battery_archive_csv",
            "normalization": "Battery Archive v1: charging_positive to charging_positive, labelled units to s, V, A, Ah and \u00b0C. Preserve Cycle_Index.",
            "study_url": "https://www.batteryarchive.org/snl_study.html",
            "test_summary": "Sandia 18650 LFP cycling at 15 \u00b0C, 0\u2013100% SOC, 0.5C charge and 1C discharge with capacity checks.",
            "url": "https://raw.githubusercontent.com/TRI-AMDD/beep/f2b984e4bbf54554d9514c1defc81d09ac2a3dee/tests/test_files/SNL_18650_LFP_15C_0-100_0.5-1C_a_timeseries.csv"
          }
        },
        "storage": {
          "content_sha256": "79e7946c298b367100991a7292bce76a7e2f5dbbf4d0f0b7d24ae1303e903f48",
          "row_count": 465885,
          "schema_version": "cycling.v1",
          "uri": "aging/battery-archive-snl-lfp.parquet"
        }
      }
    ],
    "method_name": "cycle_capacity",
    "method_version": "1.0",
    "random_seed": null,
    "resolved_config": {
      "dataset": {
        "dataset_id": "battery-archive-snl-lfp",
        "revision": 1
      },
      "lens": "aging",
      "method": {
        "current_threshold_a": 0.001,
        "integration_rule": "step_aware_trapezoid",
        "maximum_gap_s": 601.0,
        "method_version": "1.0"
      },
      "nominal_capacity_ah": null,
      "selection": {
        "cell_ids": null,
        "cycle_range": null,
        "design_ids": null,
        "origin": null,
        "protocol_family": "aging",
        "temperature_range_c": null,
        "test_run_ids": null
      }
    },
    "resolved_config_artifact": null,
    "resolved_config_sha256": "e074c56e204e60f91eff4d5bf632ac68d628fa0406ec88addd2fc14900dbf0de",
    "tool_name": "analyze_cycle_capacity",
    "tool_version": "1.0"
  },
  "cycles_1_3": {
    "analysis_id": "capacity-2b77b72efcd9",
    "code_revision": "13e8f8c9110c1504ef7727c4f3be9e2f08f482c7",
    "environment_sha256": "16d749b1f8dc435bafdd4e27aca33cfee2dad7448ace4a7cf228b1a2ebea5d63",
    "executed_at": "2026-12-25T02:47:50.416622Z",
    "input_artifacts": [],
    "input_datasets": [
      {
        "dataset_id": "battery-archive-snl-lfp",
        "modality": "cycling",
        "origin": "experimental",
        "revision": 1,
        "source": {
          "cell_id": null,
          "protocol_id": "battery-archive-snl-lfp",
          "protocol_revision": 1,
          "test_run_id": "battery-archive-snl-lfp-run",
          "upstream": {
            "cell_id": "SNL_18650_LFP_15C_0-100_0.5-1C_a",
            "content_sha256": "0c9cfabb3146173fa4c6d41690cf68f55fdbf3d6a5c8ea7d6c825e9b1812c1df",
            "format": "battery_archive_csv",
            "normalization": "Battery Archive v1: charging_positive to charging_positive, labelled units to s, V, A, Ah and \u00b0C. Preserve Cycle_Index.",
            "study_url": "https://www.batteryarchive.org/snl_study.html",
            "test_summary": "Sandia 18650 LFP cycling at 15 \u00b0C, 0\u2013100% SOC, 0.5C charge and 1C discharge with capacity checks.",
            "url": "https://raw.githubusercontent.com/TRI-AMDD/beep/f2b984e4bbf54554d9514c1defc81d09ac2a3dee/tests/test_files/SNL_18650_LFP_15C_0-100_0.5-1C_a_timeseries.csv"
          }
        },
        "storage": {
          "content_sha256": "79e7946c298b367100991a7292bce76a7e2f5dbbf4d0f0b7d24ae1303e903f48",
          "row_count": 465885,
          "schema_version": "cycling.v1",
          "uri": "aging/battery-archive-snl-lfp.parquet"
        }
      }
    ],
    "method_name": "cycle_capacity",
    "method_version": "1.0",
    "random_seed": null,
    "resolved_config": {
      "dataset": null,
      "lens": "aging",
      "method": {
        "current_threshold_a": 0.001,
        "integration_rule": "step_aware_trapezoid",
        "maximum_gap_s": 60.1,
        "method_version": "1.0"
      },
      "nominal_capacity_ah": null,
      "selection": {
        "cell_ids": null,
        "cycle_range": {
          "maximum": 3,
          "minimum": 1
        },
        "design_ids": null,
        "origin": null,
        "protocol_family": "aging",
        "temperature_range_c": null,
        "test_run_ids": null
      }
    },
    "resolved_config_artifact": null,
    "resolved_config_sha256": "a19d2f9e3ee8fb3bc14e98bec55b345de65687bfe9def789bebd25efb443dff3",
    "tool_name": "analyze_cycle_capacity",
    "tool_version": "1.0"
  },
  "study_credit": "Sandia experiment by [Preger et al. (2020)](https://doi.org/10.1149/1945-7111/abae37). Data from [Battery Archive](https://www.batteryarchive.org/snl_study.html) via the public BEEP sample."
}
```
