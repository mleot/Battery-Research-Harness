# Cycle capacity

## Intent

Use the same charge and discharge capacity calculation for capacity across aging cycles and
capacity at different discharge rates. Preserve the protocol family, source cycle rows, dataset
revision, method settings, and diagnostics with the result.

| Lens | Read the result by | Usable observation |
| --- | --- | --- |
| `aging` | Source cycle index within each dataset | Both a charge and a discharge inside the recorded cycle. |
| `rate_capability` | Observed mean discharge current in A, or C-rate with a known nominal capacity | A discharge with an observed end can be used even when a paired recharge is absent. |

The lens selects the matching catalog protocol family. A rate result retains individual source
cycles. Select the experiment's intended rate cycles with `cycle_range` when the trace also
contains conditioning or recovery cycles. Mean discharge current describes the recorded
current profile. A varying profile can have the same mean as a constant-current test.

## Calculate capacity

Call `analyze_cycle_capacity` directly from Python or through the default tool registry and MCP.
For example, select Faraday's rate discharges and use the 5 Ah basis in the raw cycler header.

```python
from pathlib import Path

from battery.data.adapters.parquet import LocalParquetRepository
from battery.tools.handlers import analyze_cycle_capacity
from battery.tools.schemas import CapacityRequest, CycleRange, DatasetSelection

repo = LocalParquetRepository(Path("examples/generated/bda-capacity"))
result = analyze_cycle_capacity(
    CapacityRequest(
        lens="rate_capability",
        selection=DatasetSelection(
            test_run_ids=("bda-faraday-rate-run",),
            cycle_range=CycleRange(minimum=2, maximum=5),
        ),
        nominal_capacity_ah=5.0,
    ),
    repo=repo,
)
```

Use `CapacityRequest(lens="aging")` for aging data. The result preserves the observed
charge and discharge capacities in Ah and the diagnostic for any unavailable phase. C-rate
uses the request's nominal capacity or the catalog's cell-design nominal capacity when
available. The result includes the basis used.

## Capacity v1

Use canonical charging-positive current and integrate elapsed seconds within each half-open
cycle segment. Divide the positive and negative current areas by 3,600 and report both as
positive capacities. The default current deadband is 1 mA, applied before integration.

- Between samples in the same step, use linear current interpolation and split any sign change
  at its zero crossing. At a boundary marked by a change in `step_count`, hold the prior
  current until the next timestamp. Equal timestamps contribute zero area. For traces without
  step labels, use linear interpolation throughout.
- Reject a cycle with an internal sample gap above the configured limit, 60 s by default.
  Step transitions between samples are only resolved to the sampling interval.
- Use adjacent samples to detect same-sign current continuing across a cycle bookmark. Censor
  affected phases when a trace ends in active current or begins in active current after elapsed
  time zero. Integrate only the rows inside the bookmark. These checks establish coverage of
  the observed phases. They do not establish that a protocol-specific voltage or SOC cutoff
  was reached.
- Calculate mean discharge current as discharge ampere-seconds divided by observed discharge
  seconds. Calculate C-rate by dividing that mean by the stated nominal Ah.

## Acceptance criteria and evidence

| Criterion | Evidence |
| --- | --- |
| Recover synthetic capacity for both lenses. | `test_capacity.py` compares three rate cycles at 0.5C, 1C, and 2C and three declining aging cycles with the analytic fixture references. |
| Preserve per-phase applicability and canonical signs. | Regression cases cover a linear sign change, step transitions, duplicate timestamps, gaps, rest noise, active recording edges, and an unpaired discharge evaluated through both lenses. |
| Reproduce measured Faraday capacities with traceable inputs. | The measured gate verifies the source and Parquet digests and compares integrated capacity with the separate instrument counter. |

Re-import with the current importer, using the [BDA v0.2.0 release](https://zenodo.org/records/22230066)
and a new destination. The measured gate runs separately from the offline suite.

```sh
python -m examples.bda_starter /path/to/bda-canonical/0.2.0 examples/generated/bda-capacity
python -m benchmarks.measured_capacity examples/generated/bda-capacity --code-revision "$(git rev-parse HEAD)"
```

All observed discharge values were within 0.001 Ah of the terminal counter in the
[raw Faraday Maccor export](https://zenodo.org/records/18986774).

| Source cycle | Mean rate (C, rounded) | Integrated discharge (Ah) | Maccor discharge (Ah) |
| ---: | ---: | ---: | ---: |
| 2 | 0.1 | 4.997661 | 4.99776 |
| 3 | 0.5 | 4.923960 | 4.92397 |
| 4 | 1.0 | 4.929684 | 4.92974 |
| 5 | 1.5 | 4.922543 | 4.92260 |

Cycle 2 uses rows `[1254, 3469)` and gives 5.013629 Ah of charge versus 5.01328 Ah
from the terminal constant-voltage charge step. The cycler counter carries over from the prior
constant-current charge step. Cycle 5 reports `missing_charge` and remains usable for rate
capacity. Cycle 1 is conditioning and was excluded by the request.

## Review decisions

| Status | Decision and evidence |
| --- | --- |
| Decided | Restore Faraday current signs only for the pinned BDF SHA-256. The independent review joined all 6,313 BDF records to the raw export by record, cycle, and step. Maccor mode `D` identifies steps 2, 7, 12, 17, and 22. The normalized dataset is revision 2, and the receipt records the raw file hash and correction. |
| Decided | Check adjacent current without integrating across bookmarks. An independent review counterexample had a discharge split across two cycles even though both contained charge and discharge. Such a boundary now makes the affected phase unavailable. |
| Decided | Apply a deadband to avoid recognizing tiny opposite-sign rest noise as a usable phase. Use observed mean current for the rate axis and leave protocol intent to the experiment's cycle selection. |
| Deferred | Protocol-specific cutoff validation, reference-cycle selection for capacity retention, and aggregation across cells belong to later analyses. The repository maintainer owns those criteria. |

See the [review framework](review-framework.md) and [engineering rules](engineering-rules.md).
