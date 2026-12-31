"""SNL LFP aging-capacity report from the public Battery Archive sample.

Plots and artifact writes stay in this caller. Capacity integration and
capacity_trend stay in the scientific packages.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import Field, JsonValue, model_validator

from battery.data.adapters.battery_archive import BatteryArchiveSource
from battery.data.repository import DatasetPreparationError
from battery.domain.base import DomainModel, NonBlankText
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.provenance import Citation
from battery.science.capacity import CapacitySpec
from battery.science.snl_aging import (
    CHECK_CURRENT_MAX_A,
    CycleFamily,
    CycleObservation,
    compare_counters,
    cycle_observations,
    endpoint_comparison,
    fitted_capacity_ah,
)
from battery.tools.citations import citations, references
from battery.tools.handlers import analyze_cycle_capacity
from battery.tools.run_report import detect_code_revision
from battery.tools.schemas import CapacityRequest, CycleCapacityRecord

REPORT_SCHEMA = "snl-lfp-aging-report.v1"
SNAPSHOT_SLUG = "snl-lfp-aging"
FIGURE_FILES = {
    "discharge-capacity": "fig01-discharge-capacity.svg",
    "aging-capacity-trend": "fig02-aging-capacity-trend.svg",
    "check-capacity-trend": "fig03-check-capacity-trend.svg",
}
SENSITIVITY_CYCLE = 2186
AGING_GAP_S = 601.0
CHECK_GAP_S = 60.1
STUDY_CREDIT = (
    "Sandia experiment by [Preger et al. (2020)](https://doi.org/10.1149/1945-7111/abae37). "
    "Data from [Battery Archive](https://www.batteryarchive.org/snl_study.html) "
    "via the public BEEP sample."
)
AGING_COLOR = "#000000"
CHECK_COLOR = "#D00000"
FIT_COLOR = "#0072B2"
LINE_WIDTH = "1.5"
RECORDED_CYCLES_1_3_AH = (1.034083, 1.036486, 1.037150)
REQUIRED_REPORT_FIELDS = (
    "schema_version",
    "run_id",
    "title",
    "what_ran",
    "inputs",
    "method_settings",
    "code_revision",
    "diagnostics",
    "results",
    "figures",
    "applicability",
    "exclusions",
    "provenance",
    "cycles",
)


class AgingReportError(ValueError):
    """The public sample could not be verified, so the report must stop."""


class ReportStep(DomainModel):
    """One executed step in the aging report path."""

    order: int = Field(ge=1, strict=True)
    name: NonBlankText
    detail: NonBlankText


class FigureSpec(DomainModel):
    """One journal figure, its caption, and whether this run produced it."""

    figure_id: NonBlankText
    filename: NonBlankText
    title: NonBlankText
    caption: NonBlankText
    x_unit: NonBlankText
    y_unit: NonBlankText
    applicability: NonBlankText
    produced: bool
    exclusion_reason: NonBlankText | None = None

    @model_validator(mode="after")
    def _validate_filename(self) -> Self:
        expected = FIGURE_FILES.get(self.figure_id)
        if expected is None or self.filename != expected:
            raise ValueError("figure filename must match the registered figure id")
        if self.produced != (self.exclusion_reason is None):
            raise ValueError("only excluded figures require an exclusion reason")
        return self


class CycleScore(DomainModel):
    """One recorded cycle capacity used by the fade figures."""

    cycle_index: int = Field(ge=0, strict=True)
    usable: bool
    family: CycleFamily
    discharge_capacity_ah: float | None = None
    charge_capacity_ah: float | None = None
    mean_discharge_current_a: float | None = None
    diagnostic_codes: tuple[str, ...] = ()


class AgingRunReport(DomainModel):
    """Inspectable snapshot of one SNL LFP aging-capacity run."""

    citations: tuple[Citation, ...] = ()
    schema_version: Literal["snl-lfp-aging-report.v1"] = REPORT_SCHEMA
    run_id: NonBlankText
    title: NonBlankText
    what_ran: tuple[ReportStep, ...]
    inputs: dict[str, JsonValue]
    method_settings: dict[str, JsonValue]
    code_revision: NonBlankText
    diagnostics: tuple[AnalysisWarning, ...]
    results: dict[str, JsonValue]
    figures: tuple[FigureSpec, ...]
    applicability: tuple[NonBlankText, ...]
    exclusions: tuple[NonBlankText, ...]
    provenance: dict[str, JsonValue]
    cycles: tuple[CycleScore, ...]

    @model_validator(mode="after")
    def _check_inventory(self) -> Self:
        ids = [item.figure_id for item in self.figures]
        if len(ids) != len(FIGURE_FILES) or set(ids) != set(FIGURE_FILES):
            raise ValueError("expected every registered figure exactly once")
        cycles = [row.cycle_index for row in self.cycles]
        if (
            not cycles
            or cycles != sorted(set(cycles))
            or len(cycles) != self.results.get("cycle_count")
        ):
            raise ValueError("expected an ordered, complete cycle inventory")
        return self


def inspection_preview_name(figure: FigureSpec) -> str:
    """Return the phone-preview filename a reviewer opens for a produced figure."""
    return Path(figure.filename).with_suffix(".jpg").name


def archive_png_name(figure: FigureSpec) -> str:
    """Return the archive PNG filename for a produced figure."""
    return Path(figure.filename).with_suffix(".png").name


def load_report(path: Path) -> AgingRunReport:
    """Load and validate an aging run report from JSON."""
    return AgingRunReport.model_validate_json(path.read_text(encoding="utf-8"))


def verify_report_directory(directory: Path) -> AgingRunReport:
    """Check required files, figure artifacts, and the report contract."""
    if directory.is_symlink():
        raise ValueError("report package must not use symbolic links")
    report_path = directory / "report.json"
    markdown_path = directory / "report.md"
    if report_path.is_symlink() or markdown_path.is_symlink():
        raise ValueError("report files must not use symbolic links")
    if not report_path.is_file() or not markdown_path.is_file():
        raise ValueError("report directory must contain report.json and report.md")
    report = load_report(report_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    missing_fields = [name for name in REQUIRED_REPORT_FIELDS if name not in payload]
    if missing_fields:
        raise ValueError("report is missing fields: " + ", ".join(missing_fields))
    markdown = markdown_path.read_text(encoding="utf-8")
    for figure in report.figures:
        target = directory / figure.filename
        preview = directory / inspection_preview_name(figure)
        png = directory / archive_png_name(figure)
        artifacts = (target, preview, png)
        if any(item.is_symlink() for item in artifacts):
            raise ValueError("figure artifacts must not use symbolic links")
        if figure.produced:
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"produced figure file is missing: {figure.filename}")
            text = target.read_text(encoding="utf-8")
            if (
                "<svg" not in text
                or 'class="title"' in text
                or figure.x_unit not in figure.caption
                or figure.y_unit not in figure.caption
            ):
                raise ValueError(f"figure {figure.figure_id} is missing an SVG or unit caption")
            for artifact, signature in ((png, "89504e470d0a1a0a"), (preview, "ffd8ff")):
                if not artifact.is_file():
                    raise ValueError(f"missing figure artifact {artifact.name}")
                with artifact.open("rb") as stream:
                    if stream.read(len(signature) // 2) != bytes.fromhex(signature):
                        raise ValueError(f"invalid image header in {artifact.name}")
            if f"]({preview.name})" not in markdown:
                raise ValueError(f"report.md does not embed phone-preview {preview.name}")
        elif any(item.exists() for item in artifacts):
            raise ValueError(f"unproduced figure still has a file: {figure.filename}")
    return report


def _xml(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _scale(value: float, domain: tuple[float, float], pixel: tuple[float, float]) -> float:
    start, stop = domain
    left, right = pixel
    if stop == start:
        return (left + right) / 2
    return left + (value - start) / (stop - start) * (right - left)


def _domain(values: Sequence[float], pad: float = 0.08) -> tuple[float, float]:
    low = min(values)
    high = max(values)
    if low == high:
        delta = abs(low) * 0.05 or 1.0
        return low - delta, high + delta
    span = high - low
    return low - pad * span, high + pad * span


def _polyline(points: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _nice_step(span: float, max_ticks: int) -> float:
    raw = span / max(max_ticks - 1, 1)
    if raw <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = factor * magnitude
        if step >= raw:
            return step
    return 10.0 * magnitude


def _ticks(domain: tuple[float, float], count: int = 5) -> tuple[float, ...]:
    start, stop = domain
    if stop < start:
        start, stop = stop, start
    if stop == start:
        return (start,)
    step = _nice_step(stop - start, count)
    tolerance = step * 1e-9
    tick = math.ceil((start - tolerance) / step) * step
    values: list[float] = []
    for _ in range(max(count, 2)):
        if tick > stop + tolerance:
            break
        values.append(0.0 if abs(tick) < tolerance else tick)
        tick += step
    return tuple(values) or (start, stop)


def _tick_text(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(round(value))
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text


def _svg_open(width: int, height: int, label: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_xml(label)}">',
        "<style>",
        '  text { font-family: "DejaVu Sans", "Liberation Sans", sans-serif; fill: #000000; }',
        "  .axis { font-size: 14px; }",
        "  .tick { font-size: 12px; fill: #000000; }",
        "  .legend { font-size: 13px; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]


def _axes(
    parts: list[str],
    *,
    box: tuple[float, float, float, float],
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
    x_label: str,
    y_label: str,
) -> None:
    left, top, right, bottom = box
    parts.append(
        f'<rect x="{left}" y="{top}" width="{right - left}" height="{bottom - top}" '
        'fill="#ffffff" stroke="#000000" stroke-width="1"/>'
    )
    for tick in _ticks(x_domain, 6):
        x = _scale(tick, x_domain, (left, right))
        parts.append(
            f'<line x1="{x:.2f}" y1="{bottom}" x2="{x:.2f}" y2="{bottom + 4}" stroke="#000000"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.2f}" y="{bottom + 16}" text-anchor="middle">'
            f"{_tick_text(tick)}</text>"
        )
    for tick in _ticks(y_domain, 6):
        y = _scale(tick, y_domain, (bottom, top))
        parts.append(
            f'<line x1="{left - 4}" y1="{y:.2f}" x2="{left}" y2="{y:.2f}" stroke="#000000"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 6}" y="{y + 4:.2f}" text-anchor="end">'
            f"{_tick_text(tick)}</text>"
        )
    parts.append(
        f'<text class="axis" x="{(left + right) / 2:.2f}" y="{bottom + 36}" '
        f'text-anchor="middle">{_xml(x_label)}</text>'
    )
    parts.append(
        f'<text class="axis" transform="translate({left - 52:.2f} {(top + bottom) / 2:.2f}) '
        f'rotate(-90)" text-anchor="middle">{_xml(y_label)}</text>'
    )


def _line_series(
    parts: list[str],
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    box: tuple[float, float, float, float],
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
    color: str,
    dash: str = "",
) -> None:
    left, top, right, bottom = box
    points = [
        (_scale(x, x_domain, (left, right)), _scale(y, y_domain, (bottom, top)))
        for x, y in zip(xs, ys, strict=True)
    ]
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<polyline fill="none" stroke="{color}" stroke-width="{LINE_WIDTH}"{dash_attr} '
        f'points="{_polyline(points)}"/>'
    )


def _markers(
    parts: list[str],
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    box: tuple[float, float, float, float],
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
    color: str,
) -> None:
    left, top, right, bottom = box
    for x, y in zip(xs, ys, strict=True):
        cx = _scale(x, x_domain, (left, right))
        cy = _scale(y, y_domain, (bottom, top))
        parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="2.4" fill="{color}"/>')


def render_discharge_capacity(
    aging_cycles: Sequence[float],
    aging_ah: Sequence[float],
    check_cycles: Sequence[float],
    check_ah: Sequence[float],
    double_cycles: Sequence[float],
    double_ah: Sequence[float],
) -> str:
    """Plot usable discharge capacity against cycle index."""
    width, height = 520, 300
    box = (78.0, 36.0, 500.0, 230.0)
    xs = [*aging_cycles, *check_cycles, *double_cycles]
    ys = [*aging_ah, *check_ah, *double_ah]
    x_domain = _domain(xs, pad=0.02)
    y_domain = _domain(ys)
    parts = _svg_open(width, height, "Discharge capacity versus cycle")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Cycle index",
        y_label="Discharge capacity [Ah]",
    )
    if aging_cycles:
        _line_series(
            parts,
            aging_cycles,
            aging_ah,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            color=AGING_COLOR,
        )
    if check_cycles:
        _markers(
            parts,
            check_cycles,
            check_ah,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            color=CHECK_COLOR,
        )
    if double_cycles:
        _markers(
            parts,
            double_cycles,
            double_ah,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            color=FIT_COLOR,
        )
    parts.extend(
        [
            f'<line x1="92" y1="18" x2="116" y2="18" stroke="{AGING_COLOR}" '
            f'stroke-width="{LINE_WIDTH}"/>',
            '<text class="legend" x="122" y="22">1C aging</text>',
            f'<circle cx="210" cy="18" r="2.4" fill="{CHECK_COLOR}"/>',
            '<text class="legend" x="218" y="22">0.55 A check</text>',
            f'<circle cx="330" cy="18" r="2.4" fill="{FIT_COLOR}"/>',
            '<text class="legend" x="338" y="22">Two discharges</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def render_capacity_trend(
    cycles: Sequence[float],
    capacities_ah: Sequence[float],
    *,
    slope_ah_per_cycle: float,
    intercept_ah: float,
    color: str,
    label: str,
) -> str:
    """Plot measured discharge capacity and the fitted capacity_trend line."""
    width, height = 520, 300
    box = (78.0, 36.0, 500.0, 230.0)
    fit_ah = fitted_capacity_ah(
        cycles, intercept_ah=intercept_ah, slope_ah_per_cycle=slope_ah_per_cycle
    )
    x_domain = _domain(list(cycles), pad=0.02)
    y_domain = _domain([*capacities_ah, *fit_ah])
    parts = _svg_open(width, height, label)
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Cycle index",
        y_label="Discharge capacity [Ah]",
    )
    _line_series(
        parts,
        cycles,
        capacities_ah,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        color=color,
    )
    _line_series(
        parts,
        (cycles[0], cycles[-1]),
        (fit_ah[0], fit_ah[-1]),
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        color=FIT_COLOR,
        dash="6 3",
    )
    parts.extend(
        [
            f'<line x1="92" y1="18" x2="116" y2="18" stroke="{color}" stroke-width="{LINE_WIDTH}"/>',
            '<text class="legend" x="122" y="22">Measured</text>',
            f'<line x1="210" y1="18" x2="234" y2="18" stroke="{FIT_COLOR}" '
            f'stroke-width="{LINE_WIDTH}" stroke-dasharray="6 3"/>',
            '<text class="legend" x="240" y="22">capacity_trend</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def _family(record: CycleCapacityRecord, observation: CycleObservation) -> CycleScore:
    codes = tuple(item.code for item in record.metrics.diagnostics)
    discharge = record.metrics.discharge_capacity_ah
    current = record.metrics.mean_discharge_current_a
    return CycleScore(
        cycle_index=record.segment.cycle_index,
        usable=record.usable,
        family=observation.family(usable=record.usable, mean_discharge_current_a=current),
        discharge_capacity_ah=discharge,
        charge_capacity_ah=record.metrics.charge_capacity_ah,
        mean_discharge_current_a=current,
        diagnostic_codes=codes,
    )


def _trend_payload(
    rows: Sequence[CycleScore],
) -> dict[str, JsonValue]:
    from battery.science.statistics import FadeSpec, capacity_trend

    cycles = [float(row.cycle_index) for row in rows]
    capacities = [float(row.discharge_capacity_ah or 0.0) for row in rows]
    currents = [float(row.mean_discharge_current_a or 0.0) for row in rows]
    fit = capacity_trend(cycles, capacities, currents, FadeSpec())
    return {
        "cycle_count": len(rows),
        "first_cycle": rows[0].cycle_index if rows else None,
        "last_cycle": rows[-1].cycle_index if rows else None,
        "first_discharge_ah": rows[0].discharge_capacity_ah if rows else None,
        "last_discharge_ah": rows[-1].discharge_capacity_ah if rows else None,
        "slope_ah_per_cycle": fit.slope_ah_per_cycle,
        "retention_fraction": fit.retention_fraction,
        "residual_rmse_ah": fit.residual_rmse_ah,
        "intercept_ah": fit.intercept_ah,
        "diagnostics": [item.model_dump(mode="json") for item in fit.diagnostics],
    }


def _format_ah(value: float) -> str:
    return f"{value:.6f}"


def _write_jpeg_previews(directory: Path, figures: Sequence[FigureSpec]) -> None:
    rsvg = shutil.which("rsvg-convert")
    if rsvg is None:
        raise AgingReportError("rsvg-convert is required to write phone-preview JPEG figures")
    try:
        from PIL import Image
    except ImportError as error:
        raise AgingReportError("Pillow is required to write phone-preview JPEG figures") from error
    for figure in figures:
        if not figure.produced:
            continue
        svg = directory / figure.filename
        png = directory / archive_png_name(figure)
        jpeg = directory / inspection_preview_name(figure)
        subprocess.run(
            [rsvg, "-f", "png", "-z", "3", "-o", str(png), str(svg)],
            check=True,
            capture_output=True,
        )
        with Image.open(png) as image:
            preview = image.convert("RGB")
            if preview.width > 1200:
                height = round(preview.height * 1200 / preview.width)
                preview = preview.resize((1200, height))
            preview.save(jpeg, format="JPEG", quality=90)


def render_report_markdown(report: AgingRunReport) -> str:
    """Write the inspectable Markdown record for one aging run."""
    results = report.results
    lines = [
        f"# {report.title}",
        "",
        "This report records aging discharge capacity and capacity_trend on the public "
        "Sandia LFP Battery Archive sample.",
        "",
        STUDY_CREDIT,
        "",
        "## Review",
        "",
        "Open the phone-preview JPEG figures in this package, read each caption and units,",
        "and check the recorded scores. Review is inspection of those files.",
        "",
        "## What ran",
        "",
    ]
    for step in report.what_ran:
        lines.append(f"{step.order}. **{step.name}.** {step.detail}")
    lines.extend(["", "## Inputs", ""])
    for key, value in report.inputs.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Method settings", "", "```json"])
    lines.append(json.dumps(report.method_settings, indent=2, sort_keys=True))
    lines.extend(["```", "", "## Diagnostics", ""])
    if report.diagnostics:
        lines.extend(f"- {item.code}: {item.message}" for item in report.diagnostics)
    else:
        lines.append("- No report-level diagnostics.")
    lines.extend(["", "## Results", ""])
    recorded = results["recorded_cycles_1_3_ah"]
    observed = results["cycles_1_3_discharge_ah"]
    lines.append(
        "- Cycles 1–3 discharge capacity: "
        + ", ".join(_format_ah(float(value)) for value in observed)
        + " Ah."
    )
    lines.append(
        "- Recorded cycles 1–3 discharge capacity: "
        + ", ".join(f"{float(value):.6f}" for value in recorded)
        + " Ah."
    )
    if results["cycles_1_3_match_recorded"]:
        lines.append("- The new cycles 1–3 scores match the recorded 6-decimal values.")
    else:
        lines.append("- The new cycles 1–3 scores differ from the recorded 6-decimal values.")
    aging = results["aging_trend"]
    checks = results["check_trend"]
    mixed = results["mixed_trend"]
    lines.extend(
        [
            f"- Usable cycles: {results['usable_cycle_count']} of {results['cycle_count']}.",
            f"- 1C aging cycles in the trend: {aging['cycle_count']}.",
            (
                f"- 1C aging slope: {float(aging['slope_ah_per_cycle']):.6e} Ah/cycle."
                if aging["slope_ah_per_cycle"] is not None
                else "- 1C aging slope: unavailable."
            ),
            (
                f"- 1C aging retention: {float(aging['retention_fraction']):.6f}."
                if aging["retention_fraction"] is not None
                else "- 1C aging retention: unavailable."
            ),
            (
                f"- 1C aging residual RMSE: {float(aging['residual_rmse_ah']):.6f} Ah."
                if aging["residual_rmse_ah"] is not None
                else "- 1C aging residual RMSE: unavailable."
            ),
            f"- Capacity-check cycles in the trend: {checks['cycle_count']}.",
            (
                f"- Capacity-check slope: {float(checks['slope_ah_per_cycle']):.6e} Ah/cycle."
                if checks["slope_ah_per_cycle"] is not None
                else "- Capacity-check slope: unavailable."
            ),
            (
                f"- Capacity-check retention: {float(checks['retention_fraction']):.6f}."
                if checks["retention_fraction"] is not None
                else "- Capacity-check retention: unavailable."
            ),
            (
                f"- Capacity-check residual RMSE: {float(checks['residual_rmse_ah']):.6f} Ah."
                if checks["residual_rmse_ah"] is not None
                else "- Capacity-check residual RMSE: unavailable."
            ),
            (
                "- Mixed-rate capacity_trend: "
                + ("incomparable_cycles." if mixed["diagnostics"] else "returned a slope.")
            ),
        ]
    )
    sensitivity = results.get("aging_without_2186")
    if sensitivity and sensitivity["slope_ah_per_cycle"] is not None:
        lines.extend(
            [
                "",
                "## Endpoint sensitivity",
                "",
                f"Leaving out cycle 2186 gives {sensitivity['cycle_count']} cycles, "
                f"a slope of {sensitivity['slope_ah_per_cycle']:.8e} Ah/cycle and "
                f"residual RMSE of {sensitivity['residual_rmse_ah']:.8f} Ah. "
                "The primary trend above includes the cycle.",
            ]
        )
    lines.extend(["", "## Instrument comparison", ""])
    for family, comparison in results.get("counter_comparison", {}).items():
        label = "1C aging" if family == "aging" else "Capacity check"
        lines.append(
            f"- {label} median integrated minus counter capacity "
            f"{comparison['median_difference_ah']:+.8f} Ah, counter retention "
            f"{comparison['counter_retention']:.6f}."
        )
    lines.extend(["", "## Figures", ""])
    for figure in report.figures:
        if not figure.produced:
            lines.extend(
                [
                    f"### {figure.title}",
                    "",
                    f"Excluded: {figure.exclusion_reason}",
                    "",
                ]
            )
            continue
        preview = inspection_preview_name(figure)
        lines.extend(
            [
                f"### {figure.title}",
                "",
                f"![{figure.title}]({preview})",
                "",
                figure.caption,
                "",
                f"Units: {figure.x_unit}, {figure.y_unit}.",
                "",
                f"Applicability: {figure.applicability}",
                "",
            ]
        )
    lines.extend(["## Applicability", ""])
    lines.extend(f"- {note}" for note in report.applicability)
    lines.extend(["", "## Exclusions", ""])
    lines.extend(f"- {note}" for note in report.exclusions)
    lines.extend(["", "## Provenance", "", "```json"])
    lines.append(json.dumps(report.provenance, indent=2, sort_keys=True))
    lines.extend(["```", ""])
    return "\n".join(lines) + references(report.citations)


def write_aging_report(
    cache: Path,
    output_dir: Path,
    *,
    code_revision: str | None = None,
    write_counter_differences: bool = False,
) -> AgingRunReport:
    """Verify the public sample, score available cycles, and write the aging report."""
    if output_dir.is_symlink():
        raise ValueError("report output must not use symbolic links")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    source = BatteryArchiveSource(cache)
    try:
        repo = source.prepare()
        dataset = repo.get_dataset(source.dataset.dataset_id, source.dataset.revision)
        repo.verify_dataset(dataset)
    except (DatasetPreparationError, OSError, ValueError, KeyError) as error:
        raise AgingReportError(
            "Battery Archive sample is missing or digest-mismatched; the report stopped."
        ) from error

    revision = detect_code_revision(code_revision)
    capacity = analyze_cycle_capacity(
        CapacityRequest.model_validate(
            {
                "lens": "aging",
                "dataset": {
                    "dataset_id": source.dataset.dataset_id,
                    "revision": source.dataset.revision,
                },
                "method": {"maximum_gap_s": AGING_GAP_S},
            }
        ),
        repo=repo,
        code_revision=revision,
    )
    check_capacity = analyze_cycle_capacity(
        CapacityRequest.model_validate(
            {
                "lens": "aging",
                "method": {"maximum_gap_s": CHECK_GAP_S},
                "selection": {"cycle_range": {"minimum": 1, "maximum": 3}},
            }
        ),
        repo=repo,
        code_revision=revision,
    )
    observations = cycle_observations(
        repo.scan(dataset)
        .select("cycle_count", "current_ampere", "discharging_capacity_ah", "voltage_volt")
        .collect(),
        spec=CapacitySpec(maximum_gap_s=AGING_GAP_S),
    )
    scores = tuple(
        _family(record, observations[record.segment.cycle_index]) for record in capacity.cycles
    )
    if len(scores) != len(observations):
        raise AgingReportError("capacity scores do not cover the observed cycle indices")
    usable = tuple(row for row in scores if row.usable)
    aging_rows = tuple(row for row in usable if row.family == "aging")
    check_rows = tuple(row for row in usable if row.family == "capacity_check")
    double_rows = tuple(row for row in usable if row.family == "double_discharge")
    cycles_1_3 = tuple(
        float(record.metrics.discharge_capacity_ah)
        for record in check_capacity.cycles
        if record.metrics.discharge_capacity_ah is not None
    )
    match_recorded = len(cycles_1_3) == 3 and all(
        round(observed, 6) == recorded
        for observed, recorded in zip(cycles_1_3, RECORDED_CYCLES_1_3_AH, strict=True)
    )
    mixed_trend = _trend_payload(usable)
    aging_trend = _trend_payload(aging_rows)
    check_trend = _trend_payload(check_rows)
    sensitivity = _trend_payload(
        [row for row in aging_rows if row.cycle_index != SENSITIVITY_CYCLE]
    )
    endpoint, other_max = endpoint_comparison(
        observations, [row.cycle_index for row in aging_rows], cycle=SENSITIVITY_CYCLE
    )
    comparisons = {
        name: compare_counters(
            {row.cycle_index: row.discharge_capacity_ah for row in rows}, observations
        )
        for name, rows in (("aging", aging_rows), ("capacity_check", check_rows))
        if rows
    }

    figures: list[FigureSpec] = []
    rendered: dict[str, str] = {}
    if usable:
        rendered["discharge-capacity"] = render_discharge_capacity(
            [float(row.cycle_index) for row in aging_rows],
            [float(row.discharge_capacity_ah or 0.0) for row in aging_rows],
            [float(row.cycle_index) for row in check_rows],
            [float(row.discharge_capacity_ah or 0.0) for row in check_rows],
            [float(row.cycle_index) for row in double_rows],
            [float(row.discharge_capacity_ah or 0.0) for row in double_rows],
        )
        figures.append(
            FigureSpec(
                figure_id="discharge-capacity",
                filename=FIGURE_FILES["discharge-capacity"],
                title="Discharge capacity versus cycle",
                caption=(
                    "Figure 1. Discharge capacity [Ah] versus cycle index. Black is 1C aging, "
                    "red is the 0.55 A capacity check, and blue is a Cycle_Index that contains "
                    "two discharges."
                ),
                x_unit="cycle",
                y_unit="Ah",
                applicability=(
                    "Public SNL 18650 LFP sample at 15 °C. Capacity uses the aging lens."
                ),
                produced=True,
            )
        )
    else:
        figures.append(
            FigureSpec(
                figure_id="discharge-capacity",
                filename=FIGURE_FILES["discharge-capacity"],
                title="Discharge capacity versus cycle",
                caption="Figure 1. Discharge capacity [Ah] versus cycle index.",
                x_unit="cycle",
                y_unit="Ah",
                applicability="Public SNL 18650 LFP sample.",
                produced=False,
                exclusion_reason="No usable discharge capacity was available.",
            )
        )

    def _trend_figure(
        figure_id: str,
        title: str,
        rows: Sequence[CycleScore],
        trend: dict[str, JsonValue],
        color: str,
        series: str,
    ) -> FigureSpec:
        slope = trend["slope_ah_per_cycle"]
        intercept = trend["intercept_ah"]
        if rows and slope is not None and intercept is not None:
            rendered[figure_id] = render_capacity_trend(
                [float(row.cycle_index) for row in rows],
                [float(row.discharge_capacity_ah or 0.0) for row in rows],
                slope_ah_per_cycle=float(slope),
                intercept_ah=float(intercept),
                color=color,
                label=title,
            )
            return FigureSpec(
                figure_id=figure_id,
                filename=FIGURE_FILES[figure_id],
                title=title,
                caption=(
                    f"{title}. Discharge capacity [Ah] versus cycle index for {series}. "
                    "The dashed blue line is the capacity_trend fit."
                ),
                x_unit="cycle",
                y_unit="Ah",
                applicability="Comparable discharge currents under FadeSpec version 1.0.",
                produced=True,
            )
        reason = "capacity_trend did not return a comparable slope."
        if trend["diagnostics"]:
            reason = str(trend["diagnostics"][0]["message"])
        return FigureSpec(
            figure_id=figure_id,
            filename=FIGURE_FILES[figure_id],
            title=title,
            caption=f"{title}. Discharge capacity [Ah] versus cycle index.",
            x_unit="cycle",
            y_unit="Ah",
            applicability="Comparable discharge currents under FadeSpec version 1.0.",
            produced=False,
            exclusion_reason=reason,
        )

    figures.append(
        _trend_figure(
            "aging-capacity-trend",
            "Figure 2. 1C aging capacity_trend",
            aging_rows,
            aging_trend,
            AGING_COLOR,
            "1C aging cycles",
        )
    )
    figures.append(
        _trend_figure(
            "check-capacity-trend",
            "Figure 3. Capacity-check capacity_trend",
            check_rows,
            check_trend,
            CHECK_COLOR,
            "0.55 A capacity-check cycles",
        )
    )

    diagnostics = list(capacity.diagnostics)
    diagnostics.append(
        AnalysisWarning(
            code="atypical_discharge_endpoint",
            severity="warning",
            message=(
                f"Cycle {SENSITIVITY_CYCLE} ends under load at {endpoint:.3f} V. "
                f"The other 1C records end at or below {other_max:.3f} V. "
                "This may be a partial discharge. The cause is unknown and this point alone "
                "cannot establish sudden capacity loss."
            ),
            affected_ids=(str(SENSITIVITY_CYCLE),),
        )
    )
    report = AgingRunReport(
        citations=citations("capacity-trend"),
        run_id=uuid4().hex[:16],
        title="SNL LFP aging capacity fade",
        what_ran=(
            ReportStep(
                order=1,
                name="Prepare sample",
                detail=(
                    "Opened the pinned BEEP revision and verified its cached Parquet SHA-256. "
                    "The source CSV digest is checked during initial import."
                ),
            ),
            ReportStep(
                order=2,
                name="Score capacity",
                detail=(
                    "Called analyze_cycle_capacity with the aging lens on every recorded cycle "
                    f"and maximum_gap_s={AGING_GAP_S:g}."
                ),
            ),
            ReportStep(
                order=3,
                name="Compare cycles 1-3",
                detail=(
                    "Repeated cycles 1-3 with the recorded public-example setting "
                    f"maximum_gap_s={CHECK_GAP_S:g}."
                ),
            ),
            ReportStep(
                order=4,
                name="Fit capacity_trend",
                detail=(
                    "Ran capacity_trend on comparable 1C aging cycles and on comparable "
                    "0.55 A capacity-check cycles."
                ),
            ),
            ReportStep(
                order=5,
                name="Check sensitivity",
                detail="Compared integrated capacities with within-cycle counter maxima and repeated the 1C fit without cycle 2186.",
            ),
        ),
        inputs={
            "source_url": source.dataset.upstream.url,
            "dataset_id": dataset.dataset_id,
            "revision": dataset.revision,
            "cell_id": source.dataset.upstream.cell_id,
            "content_sha256": source.dataset.upstream.content_sha256,
            "row_count": dataset.storage.row_count,
            "parquet_sha256": dataset.storage.content_sha256,
        },
        method_settings={
            "capacity_lens": "aging",
            "maximum_gap_s": AGING_GAP_S,
            "check_maximum_gap_s": CHECK_GAP_S,
            "current_threshold_a": CapacitySpec().current_threshold_a,
            "fade_method_version": "1.0",
            "maximum_rate_spread_fraction": 0.02,
            "check_current_max_a": CHECK_CURRENT_MAX_A,
            "double_discharge": "Two separate runs below the negative current threshold.",
            "counter_comparison": "Integrated Ah minus maximum Discharge_Capacity (Ah) in each eligible Cycle_Index.",
        },
        code_revision=revision,
        diagnostics=tuple(diagnostics),
        results={
            "capacity_status": capacity.status,
            "cycle_count": len(scores),
            "usable_cycle_count": len(usable),
            "cycles_1_3_discharge_ah": list(cycles_1_3),
            "recorded_cycles_1_3_ah": list(RECORDED_CYCLES_1_3_AH),
            "cycles_1_3_match_recorded": match_recorded,
            "aging_trend": aging_trend,
            "aging_without_2186": sensitivity,
            "check_trend": check_trend,
            "mixed_trend": mixed_trend,
            "counter_comparison": {
                name: comparison.summary() for name, comparison in comparisons.items()
            },
            "double_discharge_cycles": [row.cycle_index for row in double_rows],
        },
        figures=tuple(figures),
        applicability=(
            "Sandia 18650 LFP cycling at 15 °C from the pinned public BEEP file.",
            "Aging capacity requires an observed charge and discharge inside the cycle.",
            "capacity_trend uses comparable discharge-current magnitudes.",
            "Interpolating across sparse current transitions can produce rate-dependent offsets. "
            "Neither integrated capacity nor the instrument counter is an absolute reference.",
        ),
        exclusions=(
            "The measured CSV stays out of Git.",
            "capacity_trend is not fitted to mixed 0.55 A and 1C cycles.",
            "Cycle_Index values that integrate two discharges stay off the 1C trend.",
            "Unavailable cycles stay in the score table and off the trend fits.",
        ),
        provenance={
            "study_credit": STUDY_CREDIT,
            "capacity": capacity.provenance.model_dump(mode="json"),
            "cycles_1_3": check_capacity.provenance.model_dump(mode="json"),
        },
        cycles=scores,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for figure in report.figures:
        if figure.produced:
            (output_dir / figure.filename).write_text(rendered[figure.figure_id], encoding="utf-8")
    _write_jpeg_previews(output_dir, report.figures)
    if write_counter_differences:
        with (output_dir / "counter-differences.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("cycle_index", "family", "integrated_minus_counter_ah"))
            for name, comparison in comparisons.items():
                for cycle, difference in comparison.differences_ah.items():
                    writer.writerow((cycle, name, difference))
    (output_dir / "report.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(render_report_markdown(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--code-revision")
    parser.add_argument(
        "--counter-differences",
        action="store_true",
        help="Write per-cycle differences for local inspection only.",
    )
    args = parser.parse_args(argv)
    report = write_aging_report(
        args.cache,
        args.output,
        code_revision=args.code_revision,
        write_counter_differences=args.counter_differences,
    )
    verify_report_directory(args.output)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
