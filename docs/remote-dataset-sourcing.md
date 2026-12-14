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
