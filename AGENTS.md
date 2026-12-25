# Battery Research

Follow [the engineering rules](docs/engineering-rules.md). Run the repository quality checks before handing off a change.

Use the [pull request review framework](docs/review-framework.md) to record intent, acceptance criteria, evidence, and consequential decisions.

## Feature evidence

For every new feature, PR and merge handoff, read and follow the [feature-evidence skill](skills/feature-evidence/SKILL.md). Deliver both a **human review** (`review.md`) and **agent evidence** (`review.json`) from the same verified observations. Link both in the handoff, human first. This applies even when the change has no plots or scientific results. Mark missing verification explicitly.

When handing off a modeling or prediction result, follow [the review packet rules](docs/review-packet.md). Write a review packet with a short review first, then the normal review, and figures embedded in the text.

## Scientific code

Put scientific calculations in the scientific packages. Give calculations explicit inputs and keep storage and client dependencies at their boundaries. Add a regression case when changing a calculation, unit or sign conversion, or applicability decision. Keep local lint suppressions specific to a rule and explain them alongside the code.

## Branches

Prefer short-lived branches based on the latest `origin/main`. Keep each branch focused on one reviewable change. Start the next independent change from updated main. Stack branches only for a real dependency and record the intended merge order. Before cleanup, verify the work reached main and check for local-only commits and uncommitted files.
