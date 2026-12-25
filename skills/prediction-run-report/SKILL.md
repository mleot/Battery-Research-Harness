---
name: prediction-run-report
description: Narrate one Chen2020 SPMe prediction report from its recorded steps, provenance, opened phone-preview figures, and recorded scores without inventing numbers.
---

# Prediction run report

Use this skill after a report package exists. The committed snapshot is
`docs/evidence/spme-chen2020-prediction/`. That directory contains
`README.md`, `report.json`, `report.md`, SVG source plots, and the
phone-preview images a reviewer opens.

## Review by opening the figures

Review means opening the phone-preview images, reading each caption and
units, and checking the recorded scores. Open every JPEG listed in the
snapshot `README.md`, including the concentration panel previews. SVG markup
is the source plot, not the inspection view.

## Read the record first

1. Open `README.md` and `report.json`. Confirm `schema_version` is
   `prediction-run-report.v1`.
2. Read `what_ran` in order. Describe only those steps.
3. Read `inputs`, method settings, `recipe_identity`, and `code_revision`.
4. Read `diagnostics`, `fallbacks`, `results`, `applicability`, and `exclusions`.
5. Read `figures`. A figure may be cited only when `produced` is true and the
   named phone-preview file is present in the package.

## Numbers and figures

Quote voltages, residuals, RMSE, bias, sample counts, SOC, temperature, and
times from `results` or `trajectories` in `report.json`, using the rounding
already written in `report.md`. Keep the recorded units: seconds, amperes
charging-positive, volts, millivolts, micrometres, and mol/m³.

Cite a figure by its `figure_id`, phone-preview filename, and caption. If a
requested figure has `produced` false, or the preview is absent, say that the
figure was not produced and give the recorded `exclusion_reason`. Do not
describe a plot, residual, or concentration field that the package does not
contain.

`require_produced_figures` in `battery.tools.run_report` is the check for
claimed figure ids. A claim for an unproduced figure is an error.

## Narrative shape

Write a short methods-and-results note for a human reader:

- What was asked: the explicit Chen2020 current recipe, initial SOC, and
  temperature.
- What ran: `predict_cell` in `spme` mode, then the DFN reference solve of
  the same recipe, then residual scoring and figure export.
- What came back: status, used engines, fallbacks, diagnostics, RMSE, bias,
  and peak residual, with units.
- What the opened phone-preview figures show, one produced figure at a time,
  using the caption and the applicability note.
- Limits: synthetic recipe, DFN as a model reference rather than a
  measurement, and any excluded modes or missing measured voltage.

Do not invent a measured-cell comparison, a learned-mode result, or a
concentration gradient that the recorded SPMe fields do not contain.
