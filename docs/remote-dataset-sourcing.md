# Remote dataset sourcing

The MCP server can list a local catalog and the pinned Faraday rate dataset from the
[Battery Data Alliance v0.2.0 release](https://zenodo.org/records/22230066).
Enable the source by supplying a cache path. The source is experimental and its canonical
dataset identity is `bda-faraday-rate` revision `2`.

```sh
python -m examples.synthetic_cycling examples/generated/synthetic-pulse
python -m battery.tools.mcp_server examples/generated/synthetic-pulse --bda-cache examples/generated/bda-cache
```

| MCP call | Behavior |
| --- | --- |
| `list_datasets({})` | Lists the local dataset and the remote entry with `status: "remote"`. After preparation the remote status is `"cached"`. Discovery uses catalog metadata and does not fetch or open measurement data. |
| `prepare_dataset({"dataset_id":"bda-faraday-rate","revision":2})` | Verifies the exact revision and returns its canonical reference. A cold cache fetches the pinned source and publishes a verified artifact. |
| `analyze_cycle_capacity` | An exact `dataset` key can trigger preparation. Existing catalog filters still apply, and broad capacity requests operate on the local catalog. |

For the measured capacity comparison, call `analyze_cycle_capacity` with these arguments:

```json
{
  "lens": "rate_capability",
  "dataset": {"dataset_id": "bda-faraday-rate", "revision": 2},
  "selection": {"cycle_range": {"minimum": 2, "maximum": 5}},
  "nominal_capacity_ah": 5.0
}
```

## Verification

```sh
python -m benchmarks.measured_remote_capacity --code-revision "$(git rev-parse HEAD)"
```

| Acceptance criterion | Evidence |
| --- | --- |
| Discovery lists local and remote revisions without touching the cache. | Live MCP listed `synthetic-pulse` and Faraday revision 2 while the cache directory remained absent. The offline unit test checks incompatible filters and unknown revisions as well. |
| Cold capacity reproduces the independent measured reference. | A fresh MCP server fetched Zenodo and yielded 4.997661, 4.923960, 4.929684, and 4.922543 Ah for cycles 2–5. All four values matched the Maccor counters within 0.001 Ah. |
| Explicit preparation returns the same reference and capacity works offline. | A fresh server process with TCP/IP sockets blocked returned the same dataset reference and identical per-cycle results. The repeatable benchmark supplies a downloader that raises if called during replay. |
| A changed source or damaged cache is rejected. | Tests reject a wrong source checksum before publication and a wrong cached artifact checksum on reuse. A failed cold fetch can be retried, and two concurrent preparations publish one verified entry. |

The [capacity method and Maccor reference](cycle-capacity.md) explain the sign convention and
comparison data.

## Decisions

| Status | Decision |
| --- | --- |
| Decided | Fetch only the operator-enabled pinned release. MCP requests supply a dataset ID and revision. Requests matching a local revision use the local catalog entry. |
| Decided | Keep remote discovery metadata separate from the verified artifact reference. Preparation retains the upstream DOI, URL and SHA-256 alongside the normalized Parquet checksum and row count. The local BDA importer and remote source share the Faraday current normalization. |
| Decided | Stage and validate the cache entry before publishing it with an atomic directory rename. A competing process can complete its own staging, and both processes use the one published entry. Cache reuse verifies the saved artifact and can run offline. |

## Battery Archive

The [archive](https://www.batteryarchive.org/) provides interactive discovery and directs
users to request complete CSVs. For publication, cite the original experiment and Battery
Archive and follow each group's terms in the [FAQ](https://www.batteryarchive.org/faq.html).
The adapter makes no access requests on your behalf. Keep local measurements, manifests
and caches private. Only enable an export for clients authorized to see it.

### Public sample

The default Archive source pins one [public BEEP test file](https://github.com/TRI-AMDD/beep/blob/f2b984e4bbf54554d9514c1defc81d09ac2a3dee/tests/test_files/SNL_18650_LFP_15C_0-100_0.5-1C_a_timeseries.csv)
from the [Sandia study](https://www.batteryarchive.org/snl_study.html), *Degradation of
Commercial Lithium-Ion Cells as a Function of Chemistry and Cycling Conditions*.
It contains a measured 18650 LFP time series. The [cell ID](https://www.batteryarchive.org/metadata.html)
describes bulk cycling. Capacity checks can use different rates.

Run the Python example or start MCP with a local catalog and a private cache.

```sh
python -m examples.battery_archive examples/generated/archive-cache
python -m examples.synthetic_cycling examples/generated/synthetic-pulse
python -m battery.tools.mcp_server examples/generated/synthetic-pulse --battery-archive-cache examples/generated/archive-cache
```

Discovery covers the local catalog and **one configured source** per server. Choose
Battery Archive or BDA. There is no live inventory crawl. Call `list_datasets({})` to
inspect `dataset.upstream.cell_id`, `study_url`, `test_summary`, `content_sha256` and
the protocol family and run ID without reading measurements. Filter by
`selection.cell_ids` or `selection.test_run_ids`. An archive ID supports filtering
without inventing a design or manufacturing batch.

Call `prepare_dataset({"dataset_id":"battery-archive-snl-lfp","revision":1})` or use
`analyze_cycle_capacity` with the exact key to prepare on demand.

```json
{
  "dataset": {"dataset_id":"battery-archive-snl-lfp","revision":1},
  "lens": "aging",
  "selection": {"cycle_range":{"minimum":1,"maximum":3}},
  "method": {"maximum_gap_s":60.1}
}
```

In Python, construct `BatteryArchiveSource(Path("examples/generated/archive-cache"))`
from `battery.data.adapters.battery_archive`. Inspect `source.dataset`, pass the source
as `remote` to `build_default_registry`, or call `repo = source.prepare()` and
`repo.scan(repo.list_datasets()[0]).collect()`. The shared Faraday cache logic checks
the staged CSV SHA-256, validates cycling.v1, then atomically publishes the catalog and
Parquet. Reopening checks the expected metadata, artifact hash, schema and row count.
Discovery status `cached` alone only indicates a catalog exists.

### Authorized local time series

Use `shasum -a 256 /absolute/path/to/export.csv` to pin the bytes. Create a private
JSON manifest like this one for the same public sample. Replace the values with
your actual export's metadata, including the documented current convention.

```json
{
  "csv_path": "/absolute/path/to/export.csv",
  "content_sha256": "0c9cfabb3146173fa4c6d41690cf68f55fdbf3d6a5c8ea7d6c825e9b1812c1df",
  "cell_id": "SNL_18650_LFP_15C_0-100_0.5-1C_a",
  "study_url": "https://www.batteryarchive.org/snl_study.html",
  "test_summary": "Sandia LFP aging at 15 °C, 0–100% SOC, 0.5C charge, 1C discharge",
  "protocol_family": "aging",
  "current_sign": "charging_positive"
}
```

```sh
python -m examples.battery_archive examples/generated/archive-cache --export /private/path/export.json
python -m battery.tools.mcp_server examples/generated/synthetic-pulse --battery-archive-cache examples/generated/archive-cache --battery-archive-export /private/path/export.json
```

In Python pass `export=ArchiveExport.model_validate_json(manifest.read_bytes())` to
`BatteryArchiveSource`. The local dataset ID hashes the pin and interpretation metadata,
excluding the path. Copy its exact key from discovery. Only the operator configures files.
Local preparation never downloads anything. Choose `aging`, `rate_capability` or `custom`.
The example applies the standard 60 s limit for local aging exports. Use the explicit
method above in MCP to reproduce the public sample results with the local copy.

| Time-series fields | Import rule |
| --- | --- |
| `Test_Time (s)`, `Voltage (V)`, `Current (A)` | Required. Also accept ms, mV and mA and divide by 1000. Negate only for declared `discharging_positive`. Preserve rest and source order. |
| `Cycle_Index` | Required. Preserve nonnegative integral values including 1.0. Reject fractions, missing values and summaries without time-series fields. |
| `Charge_Capacity (Ah)`, `Discharge_Capacity (Ah)` | Optional counters. Convert mAh to Ah. Capacity analysis integrates signed current independently. |
| `Environment_Temperature (C)`, `Cell_Temperature (C)` | Optional, kept separately. Other channels such as wall time and energy are omitted. |

### Evidence and decisions

- **Measured.** The pinned file and a local import of the same bytes produced 465,885 rows
  and identical Parquet SHA-256 in the same environment. MCP stdio verified the cached
  revision and analyzed cycles 1–3. Positive current accompanies increasing charge
  counters and negative current accompanies increasing discharge counters.
- **Decided.** The default 60 s gap limit correctly rejected intervals up to 60.029 s.
  The public example explicitly allows 60.1 s for these cycles. Method defaults remain
  unchanged. Integrated discharge was 1.034083, 1.036486 and 1.037150 Ah. CSV discharge
  counter maxima were 1.030, 1.032 and 1.033 Ah. The 4.1–4.5 mAh difference remains
  unresolved. These values demonstrate import and integration, without establishing
  counter equivalence or validating other studies.
- **Offline fixtures.** [Regression tests](../tests/test_battery_archive.py) exercise
  polarity reversal, milli-units, malformed input, metadata filtering, cache replay and
  corruption. No request-only file was used.
- **Aging fade.** The [SNL LFP aging report](snl-lfp-aging.md) scores the available
  cycles on this same pinned sample and records `capacity_trend`. Cycles 1–3 remain
  the import and integration check above.
