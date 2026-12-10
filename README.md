# Battery Research

A Python platform for battery measurements, electrochemical analysis, and reproducible workflows. Scientific code runs directly from Python. The tool and MCP interfaces sit above it so clients and agents can be replaced independently.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `battery/domain/` | Cell design and specimen metadata, protocols, test runs, dataset references, segments, parameters, and provenance |
| `battery/data/` | Storage interfaces, measurement validation, and BDF, Parquet, and PyBaMM adapters |
| `battery/science/` | Composable segmentation and electrochemical analysis |
| `battery/simulation/` | Models, parameter sets, solvers, and sensitivity analysis |
| `battery/ml/` | Dataset preparation, neural operators, and training |
| `battery/tools/` | Typed tool contracts, applicability checks, handlers, and MCP transport |
| `battery/workflows/` | Workflow graphs, execution, and provenance |
| `tests/`, `benchmarks/`, `examples/` | Automated checks, benchmark cases, and usage examples |

## Local setup

Requires Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import battery"
```

## Repository quality

See the [engineering rules](docs/engineering-rules.md) for local checks, CI, and import boundaries.

## First implementation

The modules are placeholders for an end-to-end cycling analysis. Add Pydantic v2 domain records and Polars-backed Parquet access with immutable dataset revisions. Use shared cycle and pulse segments for capacity and DCR calculations. Keep BDF charging-positive current in stored cycling data and make the sign conversion explicit at the PyBaMM boundary.

Expose DCR through typed requests, summaries, and provenance before wiring the handler into MCP. Benchmark against validated manual analyses and include missing channels, insufficient sampling, current sign errors, truncated pulses, unit mismatches, and scientifically inapplicable requests.
