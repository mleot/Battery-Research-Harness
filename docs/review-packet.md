# Review packets

When a modeling or prediction result is handed off, write a review packet. A pull request description, a regeneration command, an SVG file, or a claim that a snapshot exists is not a review. Review means reading the packet as a story: the figures in line with the text, their captions and units, and the recorded scores.

The scientific record stays in the run snapshot: `report.md`, `report.json`, and the produced figures. The packet is the inspectable reading copy of that snapshot. It does not invent scores, recompute them, or restore older wording that the copied report no longer uses.

Do not change another pull request in order to write the packet.

## Where the packet goes

This repository already keeps run evidence under `docs/evidence/`. Write one folder per run:

`docs/evidence/<run-slug>/`

Use the snapshot folder slug when one exists. The committed prediction snapshot lives at `docs/evidence/spme-chen2020-prediction/`. JSON files directly under `docs/evidence/` remain study records. A figure packet is a folder beside those records.

When the work is running in this Project, also write a Library copy of the same packet. A repository checkout cannot see Project Library paths, so the repository packet must stand on its own. In the Library copy, embed figures with absolute Library paths. Relative image links did not show for this user in that Library viewer.

## What a packet contains

Required files:

1. **`README.md`** — the review story. The same page opens with a short review, then the normal review. Each produced figure appears in the text at the point the narrative needs it.
2. **Archive PNG of every produced figure.** Keep a sharp raster copy. SVG source, a filename list, or a generation command is not a figure view.
3. **Phone preview of every produced figure**, beside the PNG. Prefer `<figure-stem>.preview.jpg`. A `.jpg` phone copy is acceptable when that is the file the README embeds. Target width about 1200 px or less. A phone viewer can refuse a large PNG.
4. **`report.md` and `report.json`**, copied unchanged beside the figures, so scores and captions can be checked without regenerating the run.

When a produced figure is multi-panel or wider than a phone, also keep one archive PNG and one preview per panel. Embed the overview and each panel preview in the story.

If a packet page is superseded, mark that old page outdated, keep it beside the current `README.md`, and point readers to the current page.

## Short review, then the normal review

Write one `README.md` with two parts, in this order:

1. **Short review first.** The recorded headline scores, the recipe or applicability those scores depend on, and the key figures inline with captions.
2. **Normal review after it.** The full review story.

Short-review text stays under 50 lines if possible, and never over 100 lines. Figure embeds and captions do not count toward that limit. Count the short-review text after its heading and before the normal-review heading. Do not count figure-embed lines. Do not count caption lines.

The short review still shows the headline scores and the key figures inline. A short score list with no figures is incomplete.

## Figures in the text

Show each produced figure in line with the text, at the point the narrative needs it. Do not park the plots in a later gallery, and do not rely on file links as the way to see a figure.

In the repository packet, embed each figure with a path a repository checkout can resolve, such as the preview filename in the same packet folder. Do not require a Project Library path to read the repository packet.

Before each figure, give the short background needed to read it: axes, series, and why this figure comes next. After the image, put the recorded caption, the units, and what to notice.

Display the phone previews, not the large archive PNGs. Quote recorded scores, captions, and recipe timing from the copied `report.md`. Re-read that copied report before finishing the README. Keep recorded timing distinctions that the report states. Do not collapse a hold time into a later return-to-zero time.

Skip excluded figures. If the report records an exclusion reason, put that reason in the README instead of a blank image.

Open every preview after writing it. A file that exists but has missing labels, clipped ticks, unreadably small ticks, or a blank canvas is not done. Open every README embed and confirm the image resolves.

## Normal review

After the short review, write the normal review as a walk through the run:

1. How to review: read this page. The figures are embedded in the text. Do not regenerate.
2. What ran, in the report's own steps.
3. What the scores mean, using the rounding already written in `report.md`.
4. Diagnostics and fallbacks, if any.
5. Each produced figure, with context, the embedded preview, and the recorded caption.
6. What the figures together show.
7. Applicability, exclusions, and provenance a person can check.
8. A short pointer that the copied report is the score source. Trajectories stay in `report.json`.

Prefer short paragraphs. Do not use a wide table as the only view of scores or provenance. “What to notice” may describe the recorded applicability and the visible shape of the plot. It must not invent scores, sample counts, or axis values that the report did not record.

## Checks

1. Re-read the copied `report.md`. Headline scores, captions, and recipe timing in the README match that file.
2. The README opens with the short review, then the normal review.
3. Short-review text is under 50 lines if possible, and never over 100. Figure-embed lines and caption lines are excluded from that count. Headline scores and key figures are still inline.
4. Every produced figure is embedded in the README text. Every target file exists and opens.
5. The repository packet can be read from a plain repository checkout. It does not depend on a Project Library path.
6. When the work is running in this Project, the Library copy exists and its figures are embedded with absolute Library paths.
7. A reviewer can read the scores from the README and the copied `report.md` without regenerating the run.

## What stays out of the packet

- Invented, recomputed, or extra-rounded scores.
- Trajectory arrays, current samples, and concentration fields. Those stay in `report.json`.
- SVG as the only figure view.
- A large PNG as the only phone view.
- File links as the way to see a figure.
- A figure gallery that sits apart from the narrative.
- A normal review with no short review first.
- Older recipe wording that the copied `report.md` no longer uses.
