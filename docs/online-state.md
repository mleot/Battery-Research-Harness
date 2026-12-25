# Estimating hidden SPMe states from streaming voltage

This research-only estimator uses a finite bank of [streaming SPMe
trajectories](transport-stream.md). Each hypothesis carries its own physical
particle stoichiometries, electrolyte trajectory and neural filter memory.
Voltage observations update the relative probabilities of these trajectories.
They never overwrite a physical state or train a network.

## Use the estimator

```python
from battery.ml.online_state import Observer, ObserverState, observe
from battery.simulation.transport_parameters import TransportParameters
from battery.tools.ensemble import load_transport

members, _, _ = load_transport("spme_hybrid")
spec = Observer(
    hypotheses=tuple(TransportParameters(initial_soc=s) for s in (0.51, 0.55, 0.59)),
    sensor_sigma_mv=2.0,
)
first = observe(spec, (0, 5, 30), (0, -2.5, -2.5), members,
                end_voltage_v=3.661356)
print(first.observation, first.state.probabilities())
print(first.posterior_stoichiometry)
saved = first.state.model_dump_json()
later = observe(spec, (30, 105, 110, 160), (-2.5, -2.5, 0, 0), members,
                previous=ObserverState.model_validate_json(saved))
print(later.time_s[0], later.forecast.voltage_v[-1])
```

Each charging-positive current packet spans 5–600 s with knots on the 5 s
grid and peak magnitude ≤4.5 A. Repeat the last time and current when resuming.
An observation in volts applies only at the final knot. The returned forecast
uses only earlier observations, even for the packet’s final sample. Read
`posterior_stoichiometry` for the **updated** estimate at that last time.
`open_loop` gives the same candidates averaged uniformly without observations.
The two solid particle surface nodes are indices 5 and 11. Supply no observation
to forecast with frozen probabilities.

## Bounds and update

[The observer](../battery/ml/online_state.py) accepts 2–8 distinct hypotheses
within the existing stream bounds. These include initial SOC 0.40–0.70,
temperature 15–35 °C, and log particle ratios within ±0.5. Each state must
retain the same parameters, ensemble weights, sensor model and packet seam.
Restart only from trusted serialized states. An invalid candidate fails the
entire packet. There is no restart, fallback, resampling or model substitution.

Start with equal weights. For hypothesis i, average its three network members’
terminal voltages, then compute zᵢ = 1000 × (observed V − predicted Vᵢ) / σ,
where σ is the assumed independent Gaussian sensor noise in mV (0.1–50).
Subtract zᵢ²/2 from each log weight and normalize by softmax. The common
Gaussian normalization cancels. If all absolute zᵢ exceed the gate (default
6, configurable 1–10), report `rejected` and keep prior weights. Missing
observations also preserve the weights. Both still advance every candidate.
Readings outside 2.5–4.2 V or nonfinite values fail validation. The gate
does not protect against persistent bias that resembles a different candidate.

## Causal holdout pilot

[The CPU benchmark](../benchmarks/online_state.py) uses the frozen hybrid
triplet and seven hypotheses. The nominal candidate has initial SOC 0.55 and
nominal negative diffusivity. Six more cross initial SOC 0.51, 0.55 and 0.59
with negative particle diffusivity log ratios −0.24 and +0.24. Other parameters
are nominal Chen2020 at 25 °C.

The four primary synthetic trajectories use a reversing ±2.5 A pulse train and
a 2.1 A chirp. Each tests (SOC, log diffusivity ratio) pairs (0.512, −0.2)
and (0.588, +0.2), just outside the discrete grid points. An uninterrupted
PyBaMM SPMe solve supplies truth. The estimator receives 20 voltage readings
at 30 s intervals through 600 s with independent 2 mV standard deviation
noise. Only the current schedule enters the forecast of the next 600 s.
The 120 held-out points span 605–1,200 s, excluding the last reading.
Particle-surface concentrations are evaluated against the corresponding
PyBaMM fields. They are never observed by the filter.

The pilot criterion requires lower pooled RMSE on voltage and **both**
particle surfaces versus the same bank with frozen uniform weights.
A failed forward model aborts the benchmark. All seven cases completed.

| Forecast | Voltage mV | Negative surface mol/m³ | Positive surface mol/m³ |
| --- | ---: | ---: | ---: |
| Uniform open loop | 34.0741 | 1,113.58 | 1,415.10 |
| Nominal candidate | 34.1044 | 1,113.58 | 1,415.10 |
| First reading only | 1.7918 | 61.22 | 74.48 |
| All 20 readings | 1.7908 | 60.73 | 74.48 |

The four cases met the criterion. A post-hoc first-reading control recovered
almost all the improvement. Voltage identified the nearest starting SOC bin
quickly. It provided weak evidence about diffusivity, with substantial mass
on both diffusivity candidates. These near-grid trials do not establish that
repeated updates reliably identify hidden parameters.

### Counterexamples

| Pulse control | Readings used | Open-loop mV | Filtered mV |
| --- | ---: | ---: | ---: |
| Nominal SOC 0.55 | 20/20 | 0.8495 | 0.0151 |
| Same nominal cell and noise, +25 mV bias | 13/20 | 0.8495 | 34.8624 |
| Post-hoc grid midpoint, SOC 0.53 | 0/20 | 17.8391 | 17.8391 |

Persistent sensor bias concentrated the posterior on the wrong SOC. At the
midpoint the guard rejected every observation. The bank cannot create missing
hypotheses, and its probabilities are conditional on this discrete sensor
model. The reference shares SPMe assumptions, the current is known exactly,
and no measured cell, sensor drift process or degradation model was validated.
Keep measured inference and uncertainty claims separate from this pilot.

## Reproduce

```sh
python -m pip install -e '.[simulation]'
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.online_state /tmp/br-online-state.json
python -m unittest discover -s tests -p 'test_modeling_online_state.py' -v
```

Use a new output path. The [recorded evidence](evidence/online-state.json)
contains all cases, seeds, final probabilities and per-case scores plus
the first case’s forecast history and voltage holdout. [Tests](../tests/test_modeling_online_state.py)
check packet causality, hidden-state carry, bounds, observation rejection,
unit conversion and report arithmetic.
