# Battery Research

Follow [the engineering rules](docs/engineering-rules.md). Run the repository quality checks before handing off a change.

Use the [pull request review framework](docs/review-framework.md) to record intent, acceptance criteria, evidence, and consequential decisions.

Put scientific calculations in the scientific packages. Give calculations explicit inputs and keep storage and client dependencies at their boundaries. Add a regression case when changing a calculation, unit or sign conversion, or applicability decision. Keep local lint suppressions specific to a rule and explain them alongside the code.
