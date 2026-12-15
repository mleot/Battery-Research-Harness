# Recovery on familiar current profiles

## Intent and controls

The [first pilot](modeling.md) found frequent bound hits on familiar profiles. Separate error in the nominal waveform from error in the response to physical parameters. Keep the previously reported transfer test closed. This diagnostic cannot qualify a model for transfer or measured-cell calibration.

## Confirmation results

**The selected quartic model met the fixed-profile diagnostic target on both recipes.** All 24 confirmation observations passed the local resolution screen. All fits and both starts converged. The selected model and direct SPMe each reached a bound once. The saved network reached a bound 24 times and the corrected network 22 times.

| Recipe | Saved B | Corrected B | Quartic | Improvement over B | Quartic bound hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pulse | 0.13977 | 0.05155 | 0.00175 | 98.8% | 1 of 12 |
| Wave | 0.04757 | 0.05956 | 0.00071 | 98.5% | 0 of 12 |

These pooled medians give equal counts to noiseless and noisy fits. For a practical comparison inspect the noisy cases separately.

| Recipe | Quartic, noiseless | Quartic, 0.25 mV | Direct SPMe, 0.25 mV | Quartic voltage RMSE, median |
| --- | ---: | ---: | ---: | ---: |
| Pulse | 0.000319 | 0.01060 | 0.01048 | 2.43 μV |
| Wave | 0.000131 | 0.00821 | 0.00789 | 1.14 μV |

[Development evidence](evidence/recovery-development.json) and [confirmation evidence](evidence/recovery-confirmation.json) include the seed, row indices, forward errors, coefficient digests, bound hits, failed attempts and per-coordinate medians. This comparison changes the model family and gives the local approximations a nominal SPMe solve. It cannot isolate the benefit of sensitivity training alone. The fresh draws use one synthetic cell model, one amplitude per family and a fixed state of charge.

**Decision.** Keep direct SPMe as the reference. The next useful comparison is a held-out amplitude within each family, with a prespecified allowance for nominal simulation cost. No result here establishes accuracy on unfamiliar profiles or measured cells.

## Plan recorded before development

* Reuse the 16 existing training trajectories for each 0.95-amplitude profile plus one nominal SPMe solve at zero log ratios. Record the training indices and reject overlaps with the original pilot and diagnostic draws.
* Use six fresh draws per profile for development (seed 20261216) and six more for confirmation (seed 20261217). Pair pulse and wave draws, voltage observations, bounds, starts and solver settings across methods. Score noiseless and 0.25 mV Gaussian noise separately. Record omitted directions using the original identifiability screen.
* Compare the saved sensitivity-trained DeepONet, a correction for its nominal voltage error, and a fixed-profile approximation trained on waveform changes and derivatives. Use direct SPMe as a numerical reference. Select the approximation on development data only and freeze it before confirmation.
* For each profile require at least a 10% reduction in pooled paired median absolute log error against the saved network, fewer bound hits, and no increase in failed fits or failed starts. Also report individual coordinate errors, voltage and derivative accuracy. These are diagnostic criteria for this experiment. The original two-direction transfer decision is unchanged.

## Method and selection

Every emulator is evaluated at the same 81 sampling times. Coordinates are the original Chen2020 log ratios in the order Dₙ, Dₚ, Rₙ, Rₚ. Voltage and Jacobian values come from the pinned SPMe model with a matching mesh, initial state, solver and recipe. Indexed training rows must match the whole simulation specification. The two stages reuse the same deterministic nominal reference at the center of the parameter box.

* **B** uses the existing sensitivity-trained DeepONet for that profile family. The corrected model adds the difference between SPMe and B at zero log ratios to every predicted waveform. It preserves B's derivatives exactly.
* **Quartic** and **tanh** share a linear expansion about the nominal SPMe waveform. They learn the residual at each time from the same 16 existing parameter draws and their log derivatives. Each electrode contributes a function of its own diffusivity and radius. This additive restriction is a modeling assumption for these fixed recipes. Neither model accepts a new current shape.
* The quartic model uses all bivariate monomials of degrees two through four per electrode. The tanh model uses a frozen hidden layer of 12 units per electrode with seed 73. Subtracting the value and tangent at the origin preserves the nominal expansion. Both candidates have 24 learned coefficients per time. Least squares fits voltage residuals and derivatives with respect to normalized input x = q / 0.25. Scaling each of four derivative rows by ½ weights their average squared error equally to voltage error. Rank-deficient fits are rejected.

The [selection function](../battery/ml/recovery_metrics.py) minimizes the worse of the pulse and wave pooled errors, excluding candidates that increase failed fits or starts on either profile. The quartic model won on development. Its worse score was 0.00440 versus 0.01425 for tanh. Confirmation checks that the source, pilot report, selected basis, training rows and coefficient digests still match development. The saved-network voltage correction alone hit bounds on all 24 development fits. It reduced pulse error but increased wave error.

## Reproduce

Use the [original pilot commands](modeling.md#reproduce-the-run) to generate the default pilot in a fresh directory, or use its existing verified artifacts. Run these commands from the repository root with the ML extra installed. Reference generation takes longer than scoring because it runs both direct inverse starts for each observation. Use a fresh output path for each experiment. Keep the same environment and source across the two stages.

```sh
export PYBAMM_DISABLE_TELEMETRY=true OMP_NUM_THREADS=1
pilot=examples/generated/my-pilot
output=examples/generated/my-recovery
python -m benchmarks.recovery_reference "$output" development
python -m benchmarks.profile_recovery "$pilot" "$output" development
python -m benchmarks.recovery_reference "$output" confirmation
python -m benchmarks.profile_recovery "$pilot" "$output" confirmation
```

Each stage produces reference JSON files, per-observation fit attempts and a summary. The paired median pools absolute coordinate errors over noiseless and noisy observations for which all methods returned estimates. Count failures on the full scored set. Bound hits count observations with at least one active optimizer bound. Noise is paired across methods and profiles by stage and draw. A noiseless observation and its noisy counterpart share the same truth.

## Engineering review

| Decision | Evidence and owner |
| --- | --- |
| Decided. Keep profile calibration separate from transfer. | The original [transfer result](modeling.md#pilot-results) is unchanged. This study uses the exact profile at training time and requires one nominal voltage and Jacobian per recipe. |
| Decided. Keep voltage and derivative units consistent with the original solver. | [Regression tests](../tests/test_modeling_recovery.py) compare analytic derivatives with central differences, recover a known quartic waveform and check the anchor at zero. |
| Decided. Refuse incompatible profiles, rank deficiency, and out-of-box evaluation. | Tests cover those boundaries, held-out perturbations, seed separation and failure accounting. Configuration, numerical code and artifacts follow the [engineering rules](engineering-rules.md). |
| Accepted risk. Six draws per stage give limited evidence. | The research maintainer owns any decision about expanding to unseen amplitudes or experimental cells. The local uncertainty values in fit attempts exclude surrogate bias and uncertainty in other physical parameters. |
