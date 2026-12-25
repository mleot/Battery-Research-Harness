# Matched SPMe architecture study

The linear branch had the lowest median test errors on both outcomes. The
reduced model had the lowest validation voltage error. These distinctions
matter because model selection must use validation alone. The difference
between the two datasets is substantial. No model here replaces the packaged
ensemble.

## Reproduce the comparison

Use the [training lab](training-lab.md) voltage-supervised archive with
`base` and `gradient`. From the repository root, run the following with
the ML dependencies and an unused output directory per seed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYBAMM_DISABLE_TELEMETRY=true
for seed in 113 127 139
do
  python -m benchmarks.training_lab examples/generated/spme-voltage \
    "examples/generated/families-$seed" --preset families --steps 200 \
    --width 48 --labels 8 --seed "$seed"
done
```

Each CPU run fixes the optimizer schedule, virtual pool of 128, eight
supervised trajectories, hybrid weights, feature construction and validation
and test splits. Changing width or steps changes the experiment. Parameter
counts and execution costs vary. See the [per-seed evidence](evidence/operator-families.json)
for manifests, split hashes, timing, parameters and errors. The inspector
in each output directory includes the 121-point drives and learned corrections.

| Architecture | Parameters | Validation mV | Validation mol/m³ | Test mV | Test mol/m³ |
| --- | ---: | ---: | ---: | ---: | ---: |
| deeponet | 4,608 | 0.0863 | 1.2554 | 0.2554 | 5.9252 |
| nonlinear | 6,912 | 0.0798 | 1.0361 | 0.2584 | 5.6254 |
| fno | 30,288 | 0.0674 | 1.1692 | 0.2500 | 5.9922 |
| recurrent | 14,976 | 0.0889 | 0.9425 | 0.2859 | 5.1722 |
| neural_ode | 6,960 | 0.0727 | 1.1042 | 0.2498 | 5.4366 |
| linear | 4,608 | 0.0577 | 0.9048 | 0.1129 | 2.2608 |
| reduced | 2,112 | 0.0557 | 1.0583 | 0.2013 | 5.2407 |
| coupled_ode | 7,488 | 0.0939 | 1.9229 | 0.3228 | 8.9208 |

Entries are medians of the three seed-specific RMSEs for terminal voltage
and electrolyte concentration. The pilot uses short training schedules and
shared synthetic holdouts. It provides no evidence about measured cells.

## Where physics enters

Every branch sees 36 current-driven features, including squared and cubed salt
deviations and their causal filters. The same solid solution, 60-node electrolyte
grid and nonlinear voltage readout apply to all. Every correction starts at zero
and conserves pore-weighted salt. Choose a branch with `--preset single
--architecture NAME`. The original pilot schedule remains available. The
explicit cross schedule compares all eight architectures and six balancing rules.

* **linear** uses a factorized linear map on those nonlinear features. Effective
  rank is bounded by width and the 36 inputs. It can still represent nonlinear
  responses to current.
* **reduced** uses a learned amplitude for each of up to eight fixed nonconstant
  cosine modes on the reflected grid. The final projection removes the
  pore-weighted mean.
* **coupled_ode** evolves the correction in the electrolyte equation. Each 5 s
  step first propagates the previous correction by the matrix exponential of
  the salt Jacobian. The network reads that propagated correction scaled by
  0.04 mol/L together with the new history features. A bounded source with
  scale 0.004 mol/L/s enters through a projected Euler update. This Lie split
  couples state and source in both directions. The linear baseline and solid
  trajectory remain prescribed. The voltage readout follows the update. This
  model does not learn a spatial solid reaction rate or feed voltage back into
  the solver. Its larger test errors warrant keeping it experimental.

The loader checks the archived diffusion step against the training bundle.
An identity substitution can conserve mass while removing all diffusion.
Replay supports the original five architectures at the exact archived source
hashes. Launch still requires a match with all installed training sources.
