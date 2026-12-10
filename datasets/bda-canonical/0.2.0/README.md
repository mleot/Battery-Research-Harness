# Canonical BDF Reference Artifacts (v0.2.0)

This record contains the canonical example artifacts of the Battery Data Format (BDF): 11 real battery cycling measurements from five institutions, each converted from a raw instrument export into BDF with the `batterydf` 0.2.0 release series and verified against the format's validation rules.

BDF is an open tabular format for battery cycling data maintained by the Battery Data Alliance. Column headers use the machine-readable notation of the BDF ontology (`test_time_second`, `voltage_volt`, `current_ampere`, ...), one key per quantity with the canonical unit baked into the key. Specification: https://battery-data-alliance.github.io/battery-data-format-ontology/pages/specification.html

## Contents

10 artifacts are CSV (`.bdf.csv`, UTF-8, LF line endings) and one is Parquet (`.bdf.parquet`). `datasets.json` is the machine-readable manifest: for every artifact it records the raw source file (URL, size, md5 on the raw-data record cited below), the converter plugin used, the sha256 of the artifact, its row count and columns, and provenance notes. `sha256sums.txt` lists the sha256 of every file for standalone verification. `dataset-report.pdf` is a visual summary: one page per dataset plotting voltage, current, and temperature against test time.

Every artifact in this record is clean: it reads back under full validation and satisfies the format's derived-column rules, with one caveat class. The Maccor and Novonix artifacts have instrument wall clocks far coarser than their sampling interval (minute vs 10-30 s, and 1 s vs ~0.15 s), which the current per-row time-scale check misreads as a unit mismatch (tracked as a checker improvement, GH #98). Their elapsed and wall-clock time agree exactly over each full test; the data is faithful to its source.

The repository additionally maintains two data-quality *test fixtures* (`__Time_Bug`, `__Outlier_Bug` filename suffixes) that keep real acquisition problems on purpose for testing and cleaning demonstrations. They are deliberately not part of this record; `datasets.json` lists them under `artifact_record.excluded_fixtures`, and their raw exports remain on the raw-data record cited below.

## Relation to other records

The raw instrument exports these artifacts were converted from are published separately: https://doi.org/10.5281/zenodo.18986774 (CC-BY-4.0). The converter is the `batterydf` Python package: https://github.com/battery-data-alliance/battery-data-format

## Versioning

This record tracks `batterydf` releases: one record version per release. This version corresponds to the 0.2.0 release series (published ahead of the final v0.2.0 tag; the artifacts are final). The concept DOI always resolves to the latest version.

## Reading the data

```python
import bdf  # pip install batterydf
df, metadata = bdf.read("FZJ__INR21700__20250606__HPPC__25degC__Digatron.bdf.csv")
```

License: CC-BY-4.0. The measurements were contributed by the institutions named in each filename and manifest entry; the original data creators are credited on the raw-data record. Please cite this record and the raw-data record when using these datasets.
