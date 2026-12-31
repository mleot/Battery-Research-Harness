# Research provenance

[Browse the index](research-index.md) · [Export BibTeX](research.bib) · [Experiment index](experiment-index.md)

Use one read-only operation offline. Omit the ID for discovery. An exact, case-sensitive ID returns directly related methods with all their sources. A paper lookup can therefore include co-cited papers. Inspect each method's papers to distinguish them.

```python
from battery.tools.research import research

for method in research("brendel").methods:
    print(method.id, method.difference, method.evidence)
print(research("mixed-current").papers)
```

HTTP uses GET `/v1/research` or `/v1/research?id=mixed-current`. MCP uses `research` with `{}` or `{"id":"P004"}`. Read structuredContent for the same fields. An unknown ID returns status `unknown_id` and empty collections (HTTP 200). Blank IDs fail validation (Python ValidationError, HTTP 422, MCP invalid arguments).

## Add a citation

Edit [research.json](../battery/tools/research.json) only. Keep IDs stable. Reserve numbered library IDs for confirmed legacy entries. Record full authors and publication year from Crossref for DOI records or submission year from arXiv, with publisher metadata for P004. Check the actual paper before adding a locator. Add dataset and software records separately. Link a method to its implementation, specific differences and archived evidence. Use an empty paper list for independent work. Increment the schema version for incompatible changes.

Run `python -m scripts.research_index --write`, review both exports and run `python -m scripts.research_index` offline. The maintainer reviews attribution and score wording against linked originals. Automated checks cover structure and links, not scientific equivalence.

## Coverage audit

* Particle study and application mixtures share the Brendel design. Only the surface metric is identified as reproduced. Appendix B isolates smoothness. The three-way mixture is local. See the [CPU packet](evidence/application-mixtures/README.md).
* Training Lab covers four paper-based balancing rules. Fixed weighting and the local curriculum have no separate paper. Architecture families and optimizer internals have no verified lineage here.
* Physics learning preserves P001 Artiphy, P003 impedance and P004 SAGE. The proposed R001 is not a paper. No other library numbers are inferred.
* Thermal aging and transport confidence have mechanism and calibration sources. Measured calibration, holdout, drive and capacity experiments distinguish the original study from the data release.
* The experiment index and evidence directory also contain local controls, recovery, active sampling, state, derivative, DFN and replay studies. Unmapped records remain unassigned pending source review. Historical reports are unchanged. Current coverage is by linked experiment, not every run or fitted weight. Source links identify records, without granting reuse rights.

## Generated results

Read `result.provenance.citations` on predictions. Each entry snapshots the paper ID, title, URL and contributing methods. Resolve each method with `research(method_id)` for the implementation, data and archived comparisons. Execution settings and code revision remain in provenance. The resolved-config digest excludes these annotations.

Citations describe the returned trajectory. A rejected neural estimate that falls back to physics cites the Chen parameterization. Consult diagnostics for the attempted model. Accepted confidence predictions also cite split calibration. A failed prediction has no output citations. Only the packaged LG M50 curve and the measured dynamics path identify the local measured calibration.

For experiment JSON, inspect `citations` at the trial or run level for multi-arm studies and at report level for shared methods. An adaptive paper requires at least two active objectives. The lab and particle inspectors list the union of sources across trials. The SPMe/DFN, transfer, TU Berlin and Sandia reports include Markdown links. Old snapshots load without retroactive attribution.

Keep outstanding particle checkpoints on the source revision that created them. Worker identity includes the runner file. The raw drive-cycle and drive-scale runners are hash-pinned to archived evidence and stay unchanged. Use the drive report and research index for their sources.
