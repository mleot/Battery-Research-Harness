---
name: feature-evidence
description: Produce and verify paired human Markdown and agent JSON evidence for every Battery Research feature, pull request, and merge handoff, including changes without scientific figures.
---

# Feature evidence

Start with the user-visible outcome and the decision it supports. Follow the
[review framework](../../docs/review-framework.md) from intent through verification.
Keep one evidence record per feature and derive both views from the same observations.

## Capture evidence while working

- Identify the feature, intended behavior, base and tested revision. Include one normal case and relevant failure or boundary cases. Pair each expectation with its observed outcome and a reproducible command, test, artifact or inspection.
- Run the [repository checks](../../docs/engineering-rules.md#local-checks-and-ci). Record failures, skips, missing inputs and pending checks. Keep local and CI results separate. A test name in a diff alone proves no outcome.
- Show the strongest direct example. For a UI, inspect the rendered interaction. For MCP, inspect the human text and validate the structured payload. For scientific work, preserve input revisions, origin, method settings, units, tolerances, exclusions and diagnostics. Distinguish recorded evidence from a fresh run.
- For modeling or prediction handoffs, also follow the [review packet rules](../../docs/review-packet.md). Open the previews, embed them beside the explanation and link the unchanged run records. Keep the feature review separate from the scientific snapshot.

## Produce the pair

Use a stable feature slug under `build/review/<feature>/`. Keep generated copies out of the source diff. From the repository root, for a committed feature targeting main, run

```sh
base=$(git merge-base HEAD origin/main)
python -m scripts.change_review --base "$base" --out build/review/feature-name
```

Replace `feature-name` before running. Use the actual parent branch for a dependent PR. For a merge, compare the previous main tip with the tested main revision. Prefer the matching **Quality → Change evidence** artifact when available. Verify the base and revision in JSON. A local regeneration has no CI outcomes by default.

If changes are uncommitted, inspect staged, unstaged and relevant new files. Write the pair locally using the fields below. Mark the revision as a working tree based on the HEAD SHA and list the included paths. Never present a HEAD-only comparison as evidence of pending edits. Regenerate after the final change.

## What to hand off

1. **Agent — `review.json`.** Preserve generated fields and full precision. For a working copy include `schema_version`, `title`, `base`, `revision`, `changed_paths`, `checks` and `packets`. Add a `handoff` object to the local copy for details the generator lacks. Include `scope` (working tree, commit or merge), `intent`, `criteria` (each with `expected`, `observed`, `status` and `evidence`), `limitations` and `decisions`. Use null for unknown observations and explicit passed, failed, skipped or pending states. Keep credentials and private data out of both files.
2. **Human — `review.md`.** Lead with a short verdict, what changed, the strongest observation and the main limitation. Follow with the detailed review, including expected versus observed behavior, check outcomes, links to the evidence, consequential decisions and open questions. Put useful figures inline with captions and units. Retain generated check details. Use plain language and round only for display.

Parse the JSON, compare both views against the underlying results and open the links and figures. Fix stale paths and mismatched counts. If blocked, deliver both views with the specific gap marked pending. Link **Human review** and **Agent evidence** in the final handoff, human first. For a PR or merge, include the matching run link when available. Local files do not establish that CI ran or that a merge landed.
