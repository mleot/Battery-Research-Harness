# Conservative SPMe reconstruction and electrolyte feedback

## Decision before the transfer run

Use the frozen joint ensemble on two held-out profiles, three fresh log-parameter vectors and the [transfer grid](../examples/transfer.json). Each condition has six matched cases. Compare half-amplitude charge and discharge at 40% and 75% initial SOC and 10, 25 and 40 °C, plus a full-amplitude discharge control at 75% and 25 °C. Keep the same parameter vectors across conditions. No DFN results enter inference.

Require a 10% reduction in median field RMSE versus SPMe in all five regions per condition. For feedback, require that gain in all three electrolyte regions and voltage. Keep feedback experimental if any condition fails either requirement. Use a fixed 10 s relaxation time. Report solver failures and reject incomplete comparisons. Require the initial, inventory and discrete boundary checks to pass at numerical tolerance. Record elapsed times including simulation setup.

## Outcome and decision

**Keep solver feedback off by default.** On the complete quarter-amplitude grid the feedback run met the voltage and electrolyte thresholds in every 75% SOC group. It missed both thresholds in all six 40% SOC groups. The frozen network was trained at 75% SOC on discharges. Conservation alone did not make the correction accurate at lower SOC.

| Conditions | Groups | All five projected fields passed | Feedback passed voltage and electrolyte |
| --- | ---: | ---: | ---: |
| Full discharge control, 75% SOC, 25 °C | 1 | 1 | 1 |
| Quarter amplitude, 75% SOC | 6 | 3 | 6 |
| Quarter amplitude, 40% SOC | 6 | 0 | 0 |

The [half-amplitude attempt](evidence/feedback-half.json) completed 70 of 78 cases. Eight charging runs reached the maximum voltage event at 75% SOC, six at 10 °C and two at 25 °C. We withheld comparative scores. After the first cutoff, we chose quarter amplitude for the second grid and retained the full-amplitude control. [All 78 cases](evidence/feedback-quarter.json) completed. Each repeated control used the same three parameter vectors and two recipes. These are paired experiments, not 156 independent observations.

Across the six reduced-current groups at 75% SOC, feedback reduced median voltage RMSE by 21–27% versus SPMe. At 40% SOC it increased the error by 165–453%. The maximum relative total lithium drift in the complete grid was below 3 × 10⁻¹⁵. All reported timings include solver preparation and a single solve per stage, exclude checkpoint loading, and reflect local CPU contention with six workers.

| Path | Median time per complete-grid case |
| --- | ---: |
| SPMe including requested fields | 0.260 s |
| SPMe plus projected reconstruction | 0.281 s |
| Two passes including electrolyte feedback | 0.800 s |
| DFN | 0.538 s |

### Measured voltage check

The [FZJ replay](evidence/feedback-fzj.json) covers six discharge-and-rest windows from one pinned Battery Data Alliance HPPC file. Each starts at a step 26 to 29 transition. Preserve the measured current edges and sample the rest of the current at 15 s intervals. Initialize each window from the first rested voltage interpreted through the Chen2020 open-circuit curve. Score the following 80 voltage samples over 1,200 s. Use nominal parameters, isothermal 25 °C and no measured-data training. These are inferred initial states on an INR21700 cell whose parameters may differ from Chen2020.

| Method | Median window voltage RMSE |
| --- | ---: |
| SPMe | 50.94 mV |
| Neural voltage output | 48.45 mV |
| Electrolyte feedback | 49.46 mV |
| DFN | 50.34 mV |

The measured results support a voltage comparison only. They provide no ground truth for particle concentrations or fitted parameters. The default DFN time step initially failed on a sub-second current ramp. Using a 10⁻⁸ s initial step retained the measured edges and original tolerances. The raw prediction at the lowest inferred SOC (19.1%) included a negative surface concentration. The default check rejected that window. A secondary replay explicitly enabled the solid limiter, which reduced the radial perturbation at 693 position-time pairs in that window alone. The limiter changes reconstructed solids only. It cannot fix the neural voltage head or make a low-SOC prediction trustworthy.

## Turning checks on and off

Install the ML extra. The recorded runs used the existing [joint checkpoint](joint-dfn.md) at `examples/generated/joint-001/weights.npz`. The local feedback study archive includes this checkpoint. Extract it under `examples/generated` in a fresh checkout or pass `--weights PATH` to the transfer CLI. The default digest is pinned in [the joint report](evidence/joint-dfn.json). For a separately trained checkpoint from the same code, supply its trusted digest with `--sha256`. No training data or GPU session is needed to run transfer checks.

The original simulator remains unchanged unless explicitly configured. The [hybrid API](../battery/ml/hybrid.py) defaults to a single SPMe pass and constrained reconstruction. The [transfer preset](../examples/transfer.json) opts into the second pass and operating conditions beyond training. CLI flags override the JSON settings. Every run writes the resolved configuration to a fresh directory.

| Option | Default without a preset | Behavior |
| --- | --- | --- |
| `--arm joint` or `--arm spatial` | joint | Select the frozen field ensemble. Both have supervised spatial heads. |
| `--[no-]restore-initial` | on | Restore the SPMe initial state in the reconstruction. |
| `--[no-]conserve-lithium` | on | Restore electrolyte inventory and construct a particle extension with zero mean change. |
| `--[no-]enforce-boundaries` | on | Apply two collector and four interface constraints. |
| `--[no-]limit-solid` | off | Scale infeasible solid perturbations toward SPMe, recording each activation. Otherwise reject them. Requires conservation. |
| `--feedback-tau-s 10` or `--no-feedback` | off | Enable or disable a second SPMe solve. Feedback requires all three physical constraints. |
| `--[no-]allow-transfer` | off | Permit research outside the SOC, temperature, signed current or time grid used for training. |
| `--amplitude`, `--draws`, `--improvement` | 1, 3, 0.10 | Select current scale, paired draws and minimum fractional gain. |

The JSON axes are `soc` in fractions, `temperature_c` in °C, `directions` and `profiles`. Diagnostics and domain checks remain active even when corrections are disabled. A failed case returns nonzero and leaves the failure record on disk.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
python -m benchmarks.transfer examples/generated/my-control --draws 1
python -m benchmarks.transfer examples/generated/my-grid --config examples/transfer.json --workers 6
python -m benchmarks.transfer examples/generated/my-spatial --config examples/transfer.json --arm spatial --no-feedback
python -m benchmarks.measured_transfer /path/to/FZJ.bdf.csv --feedback-tau-s 10 --limit-solid
python -m benchmarks.verify_transfer examples/generated/feedback-quarter/records.json docs/evidence/feedback-quarter.json
```

The measured CLI verifies the original FZJ file's SHA-256 before parsing. Use the file named in [the BDA starter](../examples/bda_starter.py). The verification command re-scores the archived per-case errors and checks their digest. Fresh run timings and hashes will differ.

The [inverse review CLI](../benchmarks/review_joint.py) operates on the original complete joint study directory. Select any two saved approaches from `voltage`, `sensitivity`, `spatial`, `joint` and `tangent`. Set `--max-log-sd` for the screen, `--no-screen-truth` for all cases or `--no-extra-bounds` for a stricter decision. It checks both fit failures and failed starts and leaves the original evidence intact.

```sh
python -m benchmarks.review_joint examples/generated/joint-001 --candidate joint --baseline voltage --minimum-pairs 8 --improvement 0.10 --no-extra-bounds
```

Use the same calculations independently of the benchmark. No DFN labels enter the inference API.

```python
from pathlib import Path
import numpy as np
from battery.ml.field_constraints import FieldOptions
from battery.ml.hybrid import run_hybrid
from battery.ml.joint_design import joint_recipe
from benchmarks.hybrid_weights import load_ensemble

options = FieldOptions(feedback_tau_s=10)
ensemble = load_ensemble(Path("examples/generated/joint-001/weights.npz"), options.arm)
result = run_hybrid(joint_recipe(("stairs", 0)), np.zeros(4), ensemble, options)
print(result.constraints.after, result.solver_checks)
```

## Physical implementation and review

- [Projection](../battery/ml/field_constraints.py) uses a quadratic zero-gradient stencil at the collectors, a linear concentration match and a porosity-adjusted diffusive flux match at each interface. A uniform shift restores the porosity- and thickness-weighted initial inventory. The reported interface residual is for normalized discrete stencils in mol/m³. The solver's own zero collector flux is checked separately.
- The particle head predicts surfaces. A six-shell extension applies equal shifts at the last two centers and a compensating shift in the inner four using spherical volume weights. This preserves the original endpoint gradients and the mean of each SPMe particle. The extension is an assumed radial shape. These internal radial fields have no DFN validation.
- [Feedback](../battery/simulation/feedback.py) uses the first pass to form a time and space dependent electrolyte target. In a second solve PyBaMM adds the difference between target and live porosity-weighted electrolyte concentrations, minus its through-thickness mean, divided by the relaxation time. This changes the electrolyte equation and preserves its net inventory. The solid equations and solver boundary conditions stay intact. The solver uses a fixed target trajectory and does not re-evaluate the neural network at each integration step. Changing the parameter vector or requesting derivatives requires a new formulation and is rejected.
- **Decided.** Keep both out-of-domain use and feedback opt-in. [Tests](../tests/test_modeling_feedback.py) cover individual switches, current sign, unit handling, inventory, gradient and interface behavior, infeasible surfaces, solver response and archive selection.
- **Open.** The research maintainer should train on a broader SOC range and hold out entire SOC bands before using feedback more broadly. Retain the measured voltage comparison as a separate check. No real-cell field or speedup claim follows from the synthetic results.
