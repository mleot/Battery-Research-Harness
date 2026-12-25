# Two opt-in prediction paths

Choose the profile according to the experiment. The installed model card
supplies runnable examples. All currents are charging-positive amperes and
knots interpolate linearly. Responses include time in seconds, terminal
voltage in volts, the engine actually used and execution provenance.

| Task | Python or MCP tool | Model card field | CLI option | HTTP POST |
| --- | --- | --- | --- | --- |
| Synthetic transport selection and uncertainty | `predict_confident` | `confidence_example` | `--confident` | `/v1/predictions/confident` |
| LG M50 discharge start | `predict_measured` | `measured_example` | `--measured` | `/v1/predictions/measured` |

### Python and CLI

```python
from battery.tools.cell import describe_predictor
from battery.tools.measured import predict_measured
from battery.tools.transport_confidence import predict_confident

card = describe_predictor()
synthetic = predict_confident(card.confidence_example)
rested = predict_measured(card.measured_example)
for result in (synthetic, rested):
    print(result.status, result.diagnostics)
    if result.prediction:
        print(result.prediction.used, result.prediction.voltage_v[-1])
```

```sh
python -m pip install -e '.[simulation]'
python -m battery.tools.predict --confident-example | python -m battery.tools.predict --confident -
python -m battery.tools.predict --measured-example | python -m battery.tools.predict --measured -
```

### HTTP and MCP

Install `.[api]` and start `uvicorn battery.tools.api:app`. Open
`http://127.0.0.1:8000/docs` or send the same JSON as the CLI accepts.

```sh
python -m battery.tools.predict --measured-example | curl -sS \
  -H 'Content-Type: application/json' --data-binary @- \
  http://127.0.0.1:8000/v1/predictions/measured
```

For MCP, install `.[simulation,mcp]` and start the catalog server with
`--modeling`. Call `describe_predictor` with `{}`, or use HTTP
`GET /v1/predictor`. Pass one of the two example fields directly as arguments
to its tool. Extra keys and unsupported family names fail input validation.

### Read the result

- **Synthetic profile.** The [confidence policy](transport-confidence.md)
  selects an ensemble by objective before execution. Its voltage indicator
  concerns 5 s grid RMSE on synthetic 600 s drives. It has no measured-cell
  coverage claim. Set `error_budget_mv` to zero in the example to force a
  whole-profile restart in physics.
- **Measured profile.** The [LG study](measured-dynamics.md) learned a
  terminal-voltage correction from two starts on cell 02. The example opts in
  with `mode="dynamic"`. Omitting mode runs nominal SPMe. Supply
  `family="LG_M50"` explicitly, initial SOC, temperature and a current
  schedule starting at the first loaded sample. Serving accepts at most
  512 knots through 1,200 s, |I| ≤3 A and 20–30 °C. The correction requires
  SOC 0.999999, at least one hour of rest, 25–29 °C, at least 60 s of
  discharge and gaps ≤60 s. Every load must lie within 3% of the same
  −0.5 or −2.5 A level and total span must stay within 3% of mean magnitude.
  Compare `prediction.voltage_v` with nominal `prediction.spme_v`.
- **Fallback.** Inspect `status`, `prediction.used` and
  `prediction.fallback_reasons`. Ineligible LG corrections, missing curve
  assets or a corrected sample outside 2.5–4.2 V route the entire profile
  to nominal SPMe with `partial` status. A failed physics solve returns
  `not_applicable` without a prediction.

The [packaged LG asset](../battery/tools/lg-m50-dynamics.json) contains only
the training curve, source DOI and fitting method digest from the
[study record](evidence/measured-dynamics.json). Its SHA-256 is checked
before use and recorded in `provenance.input_artifacts`. The response’s
`training` field identifies the source cell and source file hash. Neither
held-out voltage nor caller-provided coefficients enter serving. There is no
extrapolation option. Cross-family transfer increased errors on all six
FZJ windows in the original study. The LG route rejects other families
before inference.
