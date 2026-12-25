# Pull request review

Start review with the reason for the change, the behavior a reviewer can verify, and the choices that need judgment. The [pull request template](../.github/pull_request_template.md) keeps these together. A small change may need only a sentence and one evidence link.

## Six stages

| Stage | What we do | Output |
| --- | --- | --- |
| **1. Argue** | Before opening the PR, ask an independent reviewer to challenge changes to calculations, units, applicability, or shared contracts. The author explains the rationale and the reviewer tries to find a counterexample. The reviewer can be a person or a separate agent. | Disagreements with a counterexample and a disposition. |
| **2. Capture** | Record why the change exists and what should happen in normal and boundary cases. Update the acceptance criteria as clarifications arrive. | Intent and observable acceptance criteria in the PR draft. |
| **3. Codify** | Link standing rules that apply. When a review concern recurs, consider a rule and a check that can catch it on future changes. | Scoped invariant with a source, verification method, and owner. |
| **4. Prove** | Run a check for each criterion. For calculations, record the fixture or dataset revision, method settings, expected and observed results, and tolerance where applicable. | A test, run, or reproducible observation for each criterion, with gaps marked pending. |
| **5. Debate** | A human reviewer skims settled decisions, resolves open ones or names a follow-up, and can reopen a settled choice. Discuss changes to scientific meaning explicitly. | Decision with rationale, status, evidence, and a person responsible for the outcome. |
| **6. Own** | The maintainer keeps the rules and checks current. Record choices that affect future work in a method document or an architecture decision record (ADR). | A linked durable decision and maintained checks or follow-up work. |

## Record the decision

Capture decisions when a requirement is clarified, when author and reviewer disagree, or when verification fails. In the PR, record the question, the options and their consequences, the current outcome and rationale, and the evidence. Use **Open**, **Decided**, **Accepted risk**, or **Deferred** to show the disposition. Name who can resolve an open call and link any deferred work. Keep method choices that govern future results with the versioned method documentation and cross-package choices in an ADR.

For a failed check, record the original expectation, the observation, and which part changed. A baseline bug can lead to an implementation fix. A revised definition of a valid baseline changes the requirement and needs a recorded rationale even after CI passes.

## Maintain standing rules

Use the [engineering rules](engineering-rules.md) for invariants that apply across changes. When review exposes a recurring issue, record the rule, its scope, its source, how it is verified, and who owns it. Use an AST check for a structural rule and a validator or regression test for runtime behavior. Compare a new check with human review before relying on it to block changes. The repository maintainer owns the review process and resolves open decisions about scientific meaning.

For example, science stays independent of repository adapters. The owner is the repository maintainer, the scope is `battery/science/`, and the [architecture checker](../scripts/check_architecture.py) enforces the import boundary in CI. The engineering rules explain the reason for the boundary.

## Pilot on the first DCR calculation

**Intent.** Estimate DC resistance at a requested elapsed time after pulse onset so a result can be compared with another measurement made using the same method.

| Expected behavior | Evidence |
| --- | --- |
| The 10 s estimate on the synthetic single-RC discharge is approximately 0.04479 Ω. | Verified by `DCRCalculationTests.test_synthetic_single_rc_discharge_matches_analytic_response` in [tests/test_resistance.py](../tests/test_resistance.py) against the [synthetic pulse generator](../examples/synthetic_cycling.py). |
| A 10 s request on a pulse ending at 8 s returns a structured diagnostic for that time. | Verified by `DCRCalculationTests.test_truncated_pulse_returns_structured_diagnostic_for_exceeded_time` in [tests/test_resistance.py](../tests/test_resistance.py). |
| For the default linear method, interpolation across a sampling gap larger than the method limit produces a diagnostic. | Verified by `DCRCalculationTests.test_interpolation_gap_limit_linear_and_nearest` in [tests/test_resistance.py](../tests/test_resistance.py). |
| Equivalent charge and discharge pulses on the symmetric synthetic circuit produce the same positive resistance. | Verified by `DCRCalculationTests.test_symmetric_charge_and_discharge_pulses_produce_identical_positive_resistance` in [tests/test_resistance.py](../tests/test_resistance.py). |

**Invariants.** Cycling current is charging-positive. The calculation takes measured values and a versioned method configuration as explicit inputs. The `DCRSpec` configuration tests cover the request settings. [Engineering rules](engineering-rules.md) · [Configuration tests](../tests/test_resistance.py)

### Decision example · Incomplete pre-pulse baseline

| Field | Pilot record |
| --- | --- |
| Question and status | **Decided.** Can the method report a value when a dataset has only 0.4 s of pre-pulse measurements for a 1.0 s baseline window? |
| Options | Require full time coverage and return a diagnostic when it is missing, or allow a shorter window under explicit coverage and stability criteria. Full coverage keeps the recorded window consistent across runs. A shorter window may make more archived pulses usable and introduces additional method settings. |
| Counterexample and evidence | The synthetic comparison below shows that a short, flat baseline can recover the reference, and that a drifting baseline can bias the result even with full time coverage. |
| Owner and resolution | **Decided** by the research maintainer for DCR v1: require full `baseline_window_s` coverage and return a diagnostic when coverage is incomplete; track baseline stability checks separately once a threshold is established from representative traces. |

### Synthetic baseline comparison

Use `synthetic-pulse` revision 1 at 10 Hz, with pulse onset at 5.0 s and the 10 s measurement at 15.0 s. Use the samples in `[4.0, 5.0)` s for the full baseline or `[4.6, 5.0)` s for the shortened baseline. For each drift case, ramp the pre-pulse voltage offset from −6 mV on the first available baseline sample to zero on the last. Compute the mean pre-pulse voltage and current and divide the voltage change by the current change.

| Available baseline | Samples | Voltage span | Estimate |
| --- | ---: | ---: | ---: |
| Full, flat | 10 | 0 mV | 44.787 mΩ |
| Short, flat | 4 | 0 mV | 44.787 mΩ |
| Full, drifting | 10 | 6 mV | 42.787 mΩ |
| Short, drifting | 4 | 6 mV | 42.787 mΩ |

The proposed first implementation requires the configured window and checks baseline stability separately. A valid stability threshold still needs a measurement requirement or representative traces. The four estimates above come directly from the synthetic fixture and the stated calculation. Regression tests against the production DCR function are pending.

This pilot adapts Ankit Jain’s discussion of pre-PR review, intent, standing rules, evidence, and decision ownership. [Fighting Slop at AI Engineer Code Summit](https://ai.engineer/talks/Hs6nyeN5-bw-fighting-slop)

## Reading the automatic review

Open **Actions → Quality → Summary** on a pull request or push to main. The Change evidence job runs after the three checks, including when a check fails. Start with jobs needing attention and the first failing test names. Use the job logs for tracebacks. A skipped job or an absent test count leaves a verification gap. Suites overlap across environments.

The review compares the checked-out PR merge commit with the PR base, or the new main commit with the previous main tip. It links changed research packets, quotes the opening of each short review, and shows its first available inline JPEG when supported by the viewer. If an image fails to load, open the linked packet. A folder with only a run report gets a link and an explicit gap. The review lists added test names as clues about intent. Read the tests and job logs before attributing a pass to an individual criterion.

Download the run's **review** artifact for the Markdown reading copy and versioned JSON. The JSON includes the complete changed path list, job outcomes and counts, up to three example failures per suite, and packet references. A null change list means the comparison was unavailable. For a local reading copy run `python -m scripts.change_review --base HEAD^` from the repository root. This compares committed revisions and writes to `build/review/`. It leaves CI outcomes unknown.

### Decisions and acceptance evidence

The maintainer owns the reporting conventions. The following choices keep the review grounded in the underlying run.

| Decision | Verification |
| --- | --- |
| **Decided.** Use a read-only run summary and downloadable artifact. Keep the author's criteria, interpretation and decisions in the PR. | [Quality workflow](../.github/workflows/quality.yml) and [review regression tests](../tests/test_review.py) cover job outcomes, missing comparisons and recorded figures. |
| **Decided.** Quote existing evidence. A new CI pass alone cannot establish that a benchmark was rerun. | Compare the headline and first preview with the [Sandia packet](evidence/snl-lfp-aging/README.md). Full [packet rules](review-packet.md) still apply. |
| **Decided.** Put a short Markdown review first in DCR and cycle capacity MCP responses. Preserve the JSON text block and `structuredContent` for exact values. | [Live stdio](../tests/test_mcp_server.py) and [prototype tests](../tests/test_mcp_prototype.py) exercise the transport. Clients parsing only the first text block as JSON should switch to `structuredContent`. |

For MCP handoffs, show the analysis status, sample counts, exclusions and diagnostics alongside values and units. The preview shows up to six rows, three diagnostics and three input identities. Use the structured result for all groups, settings, input hashes and artifacts. Keep measured and simulated origins visible.
