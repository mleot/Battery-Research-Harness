# DCR benchmarks and baseline stability calibration

## Intent

Verify DC resistance (`analyze_dcr` and `calculate_dcr`) against both deterministic synthetic
references and pinned experimental [Battery Data Alliance (BDA) v0.2.0](https://zenodo.org/records/22230066)
pulse datasets, and calibrate the pre-pulse baseline stability diagnostic so drifting or
step-transition-contaminated baselines are flagged without rejecting clean measured pulses.

## Baseline stability calibration

`DCRSpec.maximum_baseline_voltage_span_v` defaults to `0.005` V (5 mV) and can be set to `None`
to disable the check. When the voltage span (`max(v) - min(v)`) over the required
`[t_0 - baseline_window_s, t_0)` window exceeds the threshold, `calculate_dcr` marks each
resulting `DCREstimate` with `quality = "suspect"` and emits an `AnalysisWarning` with
`code = "unstable_baseline"` and `severity = "warning"`, while preserving the computed numeric
estimate for inspection. `analyze_dcr` excludes `"suspect"` estimates from `DCRSummary` medians
and counts them under `pulses_excluded`.

Calibration across synthetic fixtures and measured BDA v0.2.0 pulse traces (evaluated with
`baseline_window_s = 2.0`, `maximum_interpolation_gap_s = 1.5` for 1 Hz / 0.15 s cycler logs):

| Dataset / trace | Pulses evaluated | Observed baseline span | Outcome at 5 mV threshold |
| --- | ---: | ---: | --- |
| `synthetic-pulse` / `synthetic-database` | 24 HPPC | `0.0000 mV` | All `valid` |
| Drifting baseline fixture (`review-framework.md`) | 1 (6 mV ramp) | `6.0000 mV` | `suspect` (`unstable_baseline`, −2.0 mΩ bias) |
| `bda-sintef-dcir` (Novonix, 0.15 s sampling) | 113 DCIR | `0.0000 – 0.0061 mV` | All 113 `valid` (0 false rejections) |
| `bda-shandong-pulse` (Arbin) | 15 covered | `0.0000 – 0.0370 mV` | All 15 `valid` (0 false rejections) |
| `bda-fzj-hppc` clean pulses (`#1, #3, #5, #10, #17, #20`) | 6 | `0.0000 – 0.1572 mV` | All 6 `valid` |
| `bda-fzj-hppc` step-boundary-contaminated pulses | 23 | `25.5198 – 84.8859 mV` | All 23 `suspect` (`unstable_baseline`) |

### Digatron step-boundary and SINTEF DCIR findings

1. **FZJ HPPC (`bda-fzj-hppc`, Digatron)**: Rest (`PAU`) segments are logged at ~1 Hz (`~1.0 s`
   spacing), so `DCRSpec`'s default 0.2 s gap limit rejects every rest baseline as
   `incomplete_baseline`. Relaxing to `baseline_window_s = 2.0` and
   `maximum_interpolation_gap_s = 1.5` exposes 29 pulses, of which 16 are ~9.3–9.9 s HPPC
   pulses that report `truncated_pulse` at 10.0 s. On 23 of the 29 pulses, the Digatron cycler
   logs a `step_time_second = 0.0` row for the active step with `current_ampere = 0.0` while
   `voltage_volt` has already shifted by 25.5–84.9 mV. Current-threshold segmentation places that
   boundary row inside `baseline`, which shifts the baseline mean and biases DCR by 2–4 mΩ. The
   5 mV baseline stability threshold flags all 23 contaminated pulses as `suspect`
   (`unstable_baseline`) without altering DCR v1's current-based segmentation contract, while
   preserving clean estimates such as pulse `#20` (`bda-fzj-hppc:r1:pulse:20`, +5.0 A charge at
   3.62 V, 5 s DCR = `22.490075 mΩ`, `truncated_pulse` at 10 s).
2. **SINTEF DCIR (`bda-sintef-dcir`, Novonix)**: All 113 short (~18.8–19.05 s) charge and discharge
   DCIR pulses follow canonical charging-positive polarity, produce positive resistances
   (`3.77 – 9.54 mΩ` across 0.1–10 s), and have baseline voltage spans `<= 0.0061 mV`. At
   `baseline_window_s = 2.0` and `maximum_interpolation_gap_s = 1.5` (required because the
   first active-current row occurs ~1.20 s after the rest-step transition), all 113 full DCIR
   pulses pass as `valid` with zero `unstable_baseline` warnings. The remaining 23 detected
   segments are 22 slow 0.1C charge/discharge steps preceded by 60 s rest logging
   (`incomplete_baseline`) and 1 voltage-cutoff pulse (`#10`, 3.0 s, `truncated_pulse`).

## Running the benchmarks

Synthetic suite + constructed failure cases (runs offline in CI via `tests/test_benchmarks.py`):

```sh
python -m benchmarks.synthetic_suite /tmp/bench-synthetic-suite
```

Measured BDA DCR gate (requires local BDA v0.2.0 files; never commit raw BDA files):

```sh
python -m examples.bda_starter /path/to/bda-canonical/0.2.0 /tmp/bda-catalog --all
python -m benchmarks.measured_dcr /tmp/bda-catalog --code-revision "$(git rev-parse HEAD)"
```

## Acceptance criteria and references

| Criterion | Expected result | Verification |
| --- | --- | --- |
| Multi-cell synthetic DCR (24 cells × 0.1 / 1 / 10 s) | `success`, max error `<= 1e-9 Ω` | `benchmarks.synthetic_suite` |
| Multi-cell synthetic capacity (`rate_capability`, `aging`) | `success`, max error `<= 1e-9 Ah` | `benchmarks.synthetic_suite` |
| Constructed failure & missing-channel cases | Expected status & diagnostic codes; `suspect` excluded | `benchmarks.synthetic_suite` + `tests/test_benchmarks.py` |
| Drifting baseline 4-row table (`review-framework.md`) | Flat valid / incomplete; 6 mV `suspect` (`unstable_baseline`) | `tests/test_resistance.py` |
| Pinned `bda-fzj-hppc` pulse `#20` | 5 s DCR = `0.022490075 Ω` (`valid`), 10 s `truncated_pulse` | `benchmarks.measured_dcr` |
| Pinned `bda-sintef-dcir` DCIR sweep | 113 valid pulses at 5 s / 10 s, 0 `unstable_baseline` | `benchmarks.measured_dcr` |

See [engineering-rules.md](engineering-rules.md) and [review-framework.md](review-framework.md).
