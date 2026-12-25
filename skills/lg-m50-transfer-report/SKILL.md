---
name: lg-m50-transfer-report
description: Narrate the LG M50 transfer voltage report from recorded scores and produced figures without inventing numbers or treating a synthetic trace as measured.
---

# LG M50 transfer report

Use this skill after a report package exists. The package directory contains
`report.json`, `report.md`, and the SVG files listed in the report.

## Read the record first

1. Open `report.json`. Confirm `schema_version` is `lg-m50-transfer-report.v1`.
2. Read `what_ran` in order. Describe only those steps.
3. Read `inputs`, `method_settings`, `code_revision`, `diagnostics`,
   `fallbacks`, `results`, `applicability`, and `exclusions`.
4. Read `figures`. A figure may be cited only when `produced` is true and the
   named file is present in the package.

## Numbers and figures

Quote RMSE, bias, peak error, sample counts, loads, and cells from `results`
in `report.json`. Keep the recorded units: hours or seconds, amperes
charging-positive, volts, and millivolts.

Confirm `results.measured_voltage` is true before describing a measured
overlay. If a measured file could not be fetched, the report must not exist.
Do not describe a synthetic current or voltage as a laboratory trace.
Distinguish the rested voltage used to initialize the calibrated SPMe
from the discharge voltage used to score each model. Preserve the dataset
credit and license from the report when sharing its figures.

Cite a figure by its `figure_id`, filename, and caption. If a requested
figure has `produced` false, or the file is absent, say that the figure was
not produced and give the recorded `exclusion_reason`.

`require_produced_figures` in `benchmarks.m50_transfer_report` is the check
for claimed figure ids. A claim for an unproduced figure is an error.

## Narrative shape

Write a short methods-and-results note:

- What was asked: measured voltage on transfer cells 03 and 04 against the
  frozen cell 02 calibration and residual.
- What ran: verified Maccor files, calibrated `predict_cell`, and
  `predict_measured` on the 1200 s start.
- What came back: the recorded calibration and start-window scores.
- What the figures show, one produced figure at a time.
- Limits: two cells, two rates, about 26.7 °C, and the residual window of
  1200 s.

Do not invent a 5 A or 7.5 A figure, an FZJ overlay, or a concentration
field that this package does not contain.
