# Continuing the electrolyte operator across windows

The model takes a charging-positive current schedule on an absolute 5 s grid.
It advances the same Chen2020 SPMe approximation as the [600 s operator](nonlinear-spme.md).
The frozen networks still learn salt corrections only. The physical model accounts
for the particle parameters, geometry, initial SOC and temperature. This is an
explicit research extrapolation beyond nominal parameters or 600 s. It does
not change the served prediction domain or its fallback.

## Resume a drive

Install the simulation extra. This example runs without PyTorch.

```python
from battery.ml.transport_stream import TransportState, Window, advance
from battery.simulation.transport_parameters import TransportParameters
from battery.tools.ensemble import load_transport

members, _, _ = load_transport("spme_hybrid")
parameters = TransportParameters(initial_soc=0.55, log_ratios=(-0.2, 0.2, 0.1, -0.1))
first = advance(Window(parameters=parameters, time_s=(0, 595, 600),
                       current_a=(-3, -3, 0)), members)
saved = first.state.model_dump_json()
second = advance(Window(parameters=parameters, time_s=(600, 705, 995, 1000, 1200),
                        current_a=(0, 2, 2, 0, 0),
                        previous=TransportState.model_validate_json(saved)), members)
print(second.time_s[0], second.voltage_v.mean(axis=0)[-1])
```

Each window may span 5–600 s up to 24 hours of cumulative simulation. Current
knots are linearly interpolated at 5 s. Repeat the last timestamp and current in
the next input. Output includes the shared knot exactly once. Voltage is
[member, time] in V and salt is [member, time, volume] in mol/m³. Use the mean
of the three voltages after the nonlinear readout. The twelve solid
stoichiometries are shared across members.

The state stores those stoichiometries, the **linear** 60-volume salt deviation in
mol/L and the 24 filter delays for quadratic and cubic features at two memory
scales. The learned correction is a readout. Feeding it back into the linear
transition would count it twice. A state digest catches accidental edits. Only
resume checkpoints from trusted sources. The digest cannot authenticate who
produced the checkpoint. A different member fingerprint, changed configuration,
gap or inconsistent seam current is rejected. A failed packet has no new state.
Do not combine accepted prefixes with a freshly initialized fallback. For guarded
predictions use the standard predictor on the entire drive.

## Parameter transfer

Use natural log ratios in the order negative diffusivity, positive diffusivity,
negative radius, positive radius. Each coordinate spans ±0.5 relative to
Chen2020. Porosities replace inert volume with active material fractions fixed.
The optional `PorousStack` also accepts separator thickness in metres. These
bounds limit numerical inputs. They do not certify accuracy or physical
manufacturability. Other chemistries require separate models and validation.

## Reproduce and interpret

Run `python -m benchmarks.transport_stream`. The [numerical record](evidence/transport-stream.json)
uses the packaged hybrid triplet. A full PyBaMM solve with the same current knots,
temperature, porous stack and particle overrides supplies independent reference
voltages and electrolyte concentrations. Each 7,200 s trajectory has twelve
serialized and restored packets. The benchmark also checks every member against a
single uninterrupted operator evaluation within 1e-10 V and 1e-7 mol/m³.

| Simulation | Voltage RMSE, mV | Salt RMSE, mol/m³ |
| --- | ---: | ---: |
| Six alternating pulse cycles, nominal | 0.0085 | 0.197 |
| Pulse, changed particles and 15 °C | 0.0079 | 0.197 |
| Pulse, changed particles and stack at 35 °C | 0.0221 | 0.292 |
| Two-frequency drive, nominal | 0.0069 | 0.136 |
| Two-frequency drive, changed particles and 15 °C | 0.0063 | 0.136 |
| Two-frequency drive, changed particles and stack at 35 °C | 0.0108 | 0.196 |
| Review stress case, 600 s at −4 A | 8.9752 | 249.871 |

**Decided.** Keep checkpointing independent of uncertainty calibration. Independent
review found that resetting the drive at 600 s in the [pulse regression](../tests/test_modeling_transport_stream.py)
introduces a voltage discontinuity around 151 mV. The carried state removes that
numerical discontinuity. Separately, a thick separator with low porosities and
extreme particle overrides at 15 °C produced the last row despite maximum ensemble
voltage standard deviation of only 0.394 mV. Rejecting nonphysical states and
checking inventory and voltage limits is insufficient to ensure correctness.
The benchmark measures transfer to simulated cells only. No experimental or
multi-cycle degradation accuracy follows from these trajectories.
