# Battery modeling experiment index

Start with a current profile in amperes, with charging positive, and time in seconds.
A protocol specifies what to run. A measured cell record contains observations.
A PyBaMM trajectory is a synthetic reference even when its current came from a real cell.
The same numerical error can mean very different things across these three inputs.

## What can be predicted?

| Question | What goes into the model | Output and current evidence |
| --- | --- | --- |
| [Can a particle network learn diffusion?](particle-study.md) | Current functions, optional concentration labels and diffusion, flux or inventory losses | Particle concentration. Use [the long-fit record](long-particle-control.md) for the large physics control and remaining scheduled comparisons. |
| [How do objectives interact?](training-lab.md) | Matched inputs with six balancing choices | Sampled gradients before projection, effective weights and learning curves. Hard initial conditions have no trainable penalty. |
| [Does adaptive weighting help?](matched-spme.md) | Eight operators, six policies and three seeds | Compare voltage and salt jointly, then inspect four controls on 24 new simulated drives. |
| [Does derivative supervision help?](parameter-gradients.md) | Pulse and wave currents, log material parameters, simulated voltage and four sensitivity columns | Voltage and derivatives on new parameter vectors. The most favorable weighting depends on the drive. |
| [Which salt model works best?](operator-families.md) | Thirty-six filtered concentration features, common training splits, eight architectures | Electrolyte field and terminal voltage from a nonlinear readout. Validation and test rankings differ. |
| [Which experiments are worth solving?](active-sampling.md) | Unlabeled candidates and predictions from a committee | Proposed PyBaMM inputs. Matched random acquisition is the control. |
| [Can we keep state over a long drive?](transport-stream.md) | Absolute current knots, cell parameters and previous numerical checkpoint | Solid states, salt and voltage. Modified cells can produce large errors despite low spread. |
| [Can voltage narrow a hidden state?](online-state.md) | A bank of stateful hypotheses and optional noisy terminal readings | Weighted particle stoichiometry and a future forecast. Bias or missing candidates can defeat the update. |
| [Should a neural forecast be accepted?](transport-confidence.md) | Frozen task choice and calibration data independent of test drives | Whole-drive acceptance or direct SPMe/DFN replay. The indicator missed its nominal coverage target in the pilot. |
| [Can we predict a new cell?](hnei-holdout.md) | 14 HNEI cells from Battery Archive, split by cell into nine training, two validation and three test | Compare a mean curve with a circuit, a neural voltage fit and adaptive hybrid training. |
| [Does a measured correction transfer?](measured-dynamics.md) | Two rested LG M50 starts from cell 02 and nominal SPMe residuals | Voltage-only ridge correction. It helped on cells 03/04 and worsened the external FZJ pulse windows. |
| [Does the fit follow changing loads?](drive-cycles.md) | Four M50LT training drives and eight independent held-out starts | Only four held-out profiles cleared both gates. The reader overlays measured and predicted voltage without fitting on test data. |
| [Can SPMe approximate DFN fields?](dfn-operator.md) | Causal current history and simulated DFN minus SPMe discrepancies | Spatial potentials, reaction overpotentials and terminal voltage. Compare against both SPMe and linear regression. |
| [How do temperature and aging interact?](thermal-aging.md) | Matched synthetic OKane2022 pulse pairs, thermal and side-reaction settings | Heat, temperature, plating, SEI and active-material losses. These short simulations cannot establish cycle life. |

## Interfaces and decisions

* Use [guarded predictions](guarded-predictions.md) for the SDK, command line,
  HTTP and MCP examples. Direct physics remains the default.
* Keep validation for selection, separate calibration for error screening and
  complete held-out drives for final scores. Do not turn a measured or shifted
  example into a new independent test by adjusting a rule after inspecting it.
* Inspect the [single-run report](prediction-run-report.md) for a reproducible
  voltage comparison and the reasons a plot may be missing.
* Compare results only within a study. Particle percentage error, voltage RMSE
  in mV, concentration RMSE in mol/m³ and relative parameter error are distinct.
  None of these studies establishes the original bidirectional parameter-recovery gate.
