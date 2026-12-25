# A thermal SPMe with coupled aging mechanisms

This [experiment](../battery/simulation/thermal_aging.py) simulates a single
LG M50 parameterization. It has no measured inputs or learned coefficients.
The standard simulator and serving defaults are unchanged.

**Simulated result.** Doubling the surface heat-transfer coefficient reduced
peak cell temperature from 35.08 to 31.17 °C. The model retained more plated
metal at the end, 250.18 versus 220.04 µmol. A cooler trajectory alone cannot
establish a degradation benefit. This 90-minute calculation does not support
a lifetime forecast or an operating recommendation.

## Matched controls

Use the PyBaMM 26.12.0.0 SPMe with its built-in OKane2022 parameters.
At 65% SOC and 25 °C, run three 1,800 s pulse pairs without resetting states.
One pair consists of 5 s ramps around a 600 s discharge plateau at −5 A,
295 s rest, 5 s ramps around 600 s at +5 A, and 285 s rest. Each plateau
is 1 C for this 5 Ah parameter set. The recipe balances net applied charge
while moving 5.04167 Ah in absolute throughput over all three pairs.
Current is charging-positive until the shared PyBaMM sign conversion.

Every control retains swelling-only particle mechanics and stress-induced
diffusion. Changing either can alter voltage even without aging. The
sequence of interventions adds solvent-diffusion-limited solid electrolyte
interphase (SEI) growth with distributed film resistance, partially
reversible lithium plating, then stress-driven loss of active material
(LAM) on both electrodes. Cracking and porosity changes are disabled.

| Thermal model and mechanisms | Peak °C | Generated J | SEI µmol | Still plated µmol | Dead µmol | Inactive µmol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isothermal, none | 25.00 | — | 0 | 0 | 0 | 0 |
| Isothermal, coupled | 25.00 | — | 2.375 | 309.824 | 0.907 | 1.436 |
| Lumped, none | 35.03 | 2,464.34 | 0 | 0 | 0 | 0 |
| Lumped, SEI | 35.13 | 2,487.68 | 3.480 | 0 | 0 | 0 |
| Lumped, SEI + plating | 35.08 | 2,484.82 | 3.479 | 220.044 | 0.679 | 0 |
| Lumped, coupled | 35.08 | 2,484.82 | 3.479 | 220.045 | 0.679 | 0.873 |
| Lumped, coupled, stronger cooling | 31.17 | 2,656.21 | 2.968 | 250.178 | 0.753 | 1.056 |

Lithium columns show changes from the initial pools after the final rest.
Isothermal runs impose constant temperature and omit the heat budget.
The two additional runs in the [ledger](evidence/thermal-aging.json)
check output sampling and particle discretization.

## Independent accounting checks

**Heat.** The lumped model includes heat of mixing and a single cell
temperature. Check outward heat flow against `h A (T − T_ambient)` at each
sample to 1e-9 W absolute and 1e-7 relative tolerance. Surface area is
0.00531 m² and h is 10 or 20 W m⁻² K⁻¹. No separate casing state, coolant
loop or contact resistance is modeled. The effective cell heat capacity
is constant at 42.7753 J/K. Compare trapezoidal integrals of generated
and exported heat against the stored energy integral of heat capacity
over temperature. Require absolute imbalance below 0.05% of generation.

The coupled run generated 2,484.820 J and exported 2,181.942 J. Stored
energy increased by 302.828 J. Halving the output interval from 0.5 to
0.25 s reduced the residual from 0.0496 to 0.0124 J. Integration uses
adaptive IDAKLU with relative tolerance 1e-8 and absolute tolerance
1e-10, forcing every current knot. The mesh has 20 points per porous
region and 12 radial points per particle with the pinned symmetric
polynomial Galerkin method. Doubling particle points changed peak
temperature by less than 0.01 °C.

**Lithium.** Check all samples before reducing the series for display.
Active lithium is PyBaMM's total lithium in solid particles and electrolyte.
Its initial amount minus its current amount must match the sum of these
four pools within 1e-8 mol.

1. Lithium consumed by negative-electrode SEI growth.
2. Still-plated metal. Subtract dead lithium from PyBaMM's combined
   plating loss. Cross-check against direct volume-averaged plating
   concentration times negative-electrode volume.
3. Dead lithium. Multiply its own volume-averaged concentration by
   electrode thickness, height and width. The parameter set has one
   parallel electrode. This portion cannot strip in the model.
4. Lithium isolated through LAM, summed over the negative and positive
   electrodes. This is a molar amount. The separate negative and positive
   LAM percentages describe lost active material.

Require SEI plus combined plating to match the side-reaction total, and
the total loss minus side reactions to match the LAM contribution. The
direct plating and both pool checks use 1e-9 mol absolute tolerance.
The largest discrepancy across nine runs was below 7.1e-15 mol.
Still-plated metal peaked at 323.98 µmol in the coupled run and can
return to the active inventory. Counting it all as permanent loss would
overstate irreversible aging.

## Reproduce

Use a new destination for the chart export. Unsupported backend versions,
unavailable options, early voltage cutoffs and failed balances stop the run.

```sh
python -m pip install -e '.[simulation]'
export OMP_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
python -m benchmarks.thermal_aging --dashboard thermal-dashboard.json > thermal-aging.json
python -m unittest discover -s tests -p test_modeling_thermal_aging.py
```

The [chart data](evidence/thermal-dashboard.json) share the ledger's
method hash. Seven cases use 112 timestamps at every minute and every
current knot. Arrays are rounded to nine significant digits. For extrema
and heat totals use full-resolution summaries, since short peaks can occur
between displayed points. Heat arrays are null for isothermal controls.

## Inspect the recorded simulation

Run `python -m benchmarks.thermal_inspector thermal.html` and open the
resulting file in a browser. The offline viewer checks both committed
evidence files against their SHA-256 digests. It requires only Python's
standard library. Select two cases and a signal, then tap a chart or move
the slider to compare the same timestamp. The air temperature is an
assumption. Heat generation and cooling curves are available for the
lumped controls only.

## Sources and scope

The mechanism choices follow [O’Kane et al. (2022)](https://doi.org/10.1039/D2CP00417H)
and PyBaMM's [coupled degradation example](https://docs.pybamm.org/en/stable/source/examples/notebooks/models/coupled-degradation.html).
The [thermal model](https://docs.pybamm.org/en/stable/source/examples/notebooks/models/thermal-models.html)
and loss variables were checked against the installed pinned implementation.
This study applies a simplified SPMe with a synthetic duty cycle and omits
particle cracking. OKane2022 is a research parameterization with uncertain
degradation rates. The conservation checks establish internal consistency.
Experimental validation remains open.
