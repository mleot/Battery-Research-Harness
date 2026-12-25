"""Small Markdown reviews for people reading tool results or CI evidence."""

from battery.tools.markdown import plain, table
from battery.tools.schemas import CapacityResult, DCRResult


def _number(value: float | None) -> str:
    return "Unavailable" if value is None else f"{value:.7g}"


def analysis_review(result: DCRResult | CapacityResult) -> str:
    """Summarize existing observations without recalculating scientific results."""
    source = result.provenance
    lines = [f"### {plain(source.method_name)} · {result.status.replace('_', ' ')}"]
    if result.diagnostics:
        lines.append(f"**Diagnostics ({len(result.diagnostics)})**")
        lines.extend(
            f"- {plain(item.severity)} · {plain(item.code)} — {plain(item.message)}"
            for item in result.diagnostics[:3]
        )
    if isinstance(result, DCRResult):
        count = len(result.summaries)
        if count:
            lines.append(
                table(
                    ["Group", "Time (s)", "Median (Ω)", "Pulses used", "Excluded"],
                    (
                        (
                            ", ".join(f"{g.key}={g.value}" for g in row.group_values) or "All",
                            row.measurement_time_s,
                            _number(row.median_resistance_ohm),
                            row.pulses_analyzed,
                            row.pulses_excluded,
                        )
                        for row in result.summaries[:6]
                    ),
                )
            )
    else:
        count = len(result.cycles)
        lines.append(
            f"{result.lens.replace('_', ' ')} · {sum(c.usable for c in result.cycles)} of {count} usable"
        )
        if count:
            lines.append(
                table(
                    ["Dataset", "Cycle", "Charge (Ah)", "Discharge (Ah)", "Usable"],
                    (
                        (
                            f"{c.segment.dataset.dataset_id} r{c.segment.dataset.revision}",
                            c.segment.cycle_index
                            if c.segment.cycle_index is not None
                            else "Unknown",
                            _number(c.metrics.charge_capacity_ah),
                            _number(c.metrics.discharge_capacity_ah),
                            "Yes" if c.usable else "No",
                        )
                        for c in result.cycles[:6]
                    ),
                )
            )
    if not count:
        lines.append("No observations returned.")
    elif count > 6:
        lines.append(f"First 6 of {count} rows shown.")
    lines.append(
        f"Method {plain(source.method_version)} · code {plain(source.code_revision)} · "
        f"{len(source.input_datasets)} inputs · {len(result.artifacts)} artifacts"
    )
    for dataset in source.input_datasets[:3]:
        lines.append(
            f"{dataset.origin} · {plain(dataset.dataset_id)} r{plain(dataset.revision)} · "
            f"SHA-256 `{dataset.storage.content_sha256}`"
        )
    lines.append(
        "See the structured result for all rows, diagnostics, settings and input revisions."
    )
    return "\n\n".join(lines)
