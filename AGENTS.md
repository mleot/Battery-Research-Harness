# Battery Research

Follow [the engineering rules](docs/engineering-rules.md). Run the repository quality checks before handing off a change.

Use the [pull request review framework](docs/review-framework.md) to record intent, acceptance criteria, evidence, and consequential decisions.

When handing off a modeling or prediction result, follow [the review packet rules](docs/review-packet.md). Write a review packet with a short review first, then the normal review, and figures embedded in the text.

Put scientific calculations in the scientific packages. Give calculations explicit inputs and keep storage and client dependencies at their boundaries. Add a regression case when changing a calculation, unit or sign conversion, or applicability decision. Keep local lint suppressions specific to a rule and explain them alongside the code.

## Branches

Prefer short-lived branches based on the latest `origin/main`. Keep each branch focused on one reviewable change. Start the next independent change from updated main. Stack branches only for a real dependency and record the intended merge order. Before cleanup, verify the work reached main and check for local-only commits and uncommitted files.
