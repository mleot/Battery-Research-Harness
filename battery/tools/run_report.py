"""Assemble a journal-style report for one Chen2020 SPMe prediction run.

Plots and artifact writes stay in this caller. Scientific solvers return trajectories only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.provenance import AnalysisProvenance, Citation
from battery.science.voltage import VoltageScore, voltage_residuals_mv
from battery.tools.citations import references

REPORT_SCHEMA = "prediction-run-report.v1"
FIGURE_FILES = {
    "protocol-current": "fig01-protocol-current.svg",
    "voltage-overlay": "fig02-voltage-overlay.svg",
    "voltage-residual": "fig03-voltage-residual.svg",
    "residual-histogram": "fig04-residual-histogram.svg",
    "concentration-end-discharge": "fig05-concentration-end-discharge.svg",
    "concentration-region-means": "fig06-concentration-region-means.svg",
}
PANEL_PREVIEWS = {
    "concentration-end-discharge": (
        "fig05a-anode-particle.jpg",
        "fig05b-cathode-particle.jpg",
        "fig05c-electrolyte.jpg",
    ),
    "concentration-region-means": (
        "fig06a-anode-particle-mean.jpg",
        "fig06b-cathode-particle-mean.jpg",
        "fig06c-electrolyte-means.jpg",
    ),
}
# Nominal Chen2020 through-cell thicknesses used by this report path.
CHEN2020_LN_UM = 85.2
CHEN2020_LS_UM = 12.0
CHEN2020_LP_UM = 75.6
CONCENTRATION_FIELDS = (
    "Negative particle surface concentration [mol.m-3]",
    "Positive particle surface concentration [mol.m-3]",
    "Negative electrolyte concentration [mol.m-3]",
    "Separator electrolyte concentration [mol.m-3]",
    "Positive electrolyte concentration [mol.m-3]",
)
SHORT_FIELDS = (
    "Negative particle surface",
    "Positive particle surface",
    "Negative electrolyte",
    "Separator electrolyte",
    "Positive electrolyte",
)
REQUIRED_REPORT_FIELDS = (
    "schema_version",
    "run_id",
    "title",
    "what_ran",
    "inputs",
    "method_settings",
    "recipe_identity",
    "code_revision",
    "diagnostics",
    "fallbacks",
    "results",
    "figures",
    "applicability",
    "exclusions",
    "provenance",
)
SPME_COLOR = "#000000"
DFN_COLOR = "#D00000"
CURRENT_COLOR = "#0033A0"
BOUNDARY_COLOR = "#808080"
LINE_WIDTH = "1.5"


class MissingFigureError(ValueError):
    """A narrative or check claimed a figure that this report did not produce."""


class ReportStep(DomainModel):
    """One executed step in the prediction report path."""

    order: int = Field(ge=1, strict=True)
    name: NonBlankText
    detail: NonBlankText


class RecipeIdentity(DomainModel):
    """Identity of the explicit current recipe used for the prediction."""

    kind: Literal["explicit_current_recipe"] = "explicit_current_recipe"
    protocol_id: NonBlankText
    revision: int = Field(ge=1, strict=True)
    source: NonBlankText
    sample_count: int = Field(ge=2, strict=True)
    duration_s: float = Field(gt=0)
    current_convention: Literal["charging_positive"] = "charging_positive"
    catalog_dataset: None = None
    synthetic: Literal[True] = True
    chemistry: Literal["Chen2020"] = "Chen2020"


class FigureSpec(DomainModel):
    """One journal figure slot, produced or explicitly excluded."""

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
    def _produced_or_excluded(self) -> Self:
        if FIGURE_FILES.get(self.figure_id) != self.filename:
            raise ValueError("expected a registered figure ID and matching filename")
        if self.produced and self.exclusion_reason is not None:
            raise ValueError("a produced figure cannot carry an exclusion reason")
        if not self.produced and self.exclusion_reason is None:
            raise ValueError("an unproduced figure needs an exclusion reason")
        return self


class VoltageComparison(VoltageScore):
    """SPMe versus DFN voltage scores on the shared prediction grid."""

    count: int = Field(ge=2, strict=True)
    residual_definition: Literal["1000 * (V_spme - V_dfn)"] = "1000 * (V_spme - V_dfn)"


class PredictionRunReport(DomainModel):
    """Human- and agent-readable record of one modeling prediction run."""

    citations: tuple[Citation, ...] = ()
    schema_version: Literal["prediction-run-report.v1"] = REPORT_SCHEMA
    run_id: NonBlankText
    title: NonBlankText
    what_ran: tuple[ReportStep, ...]
    inputs: dict[str, JsonValue]
    method_settings: dict[str, JsonValue]
    recipe_identity: RecipeIdentity
    code_revision: NonBlankText
    diagnostics: tuple[AnalysisWarning, ...] = ()
    fallbacks: tuple[NonBlankText, ...] = ()
    results: dict[str, JsonValue]
    figures: tuple[FigureSpec, ...]
    applicability: tuple[NonBlankText, ...]
    exclusions: tuple[NonBlankText, ...]
    provenance: dict[str, JsonValue]
    trajectories: dict[str, JsonValue]

    @model_validator(mode="after")
    def _unique_figures(self) -> Self:
        ids = [figure.figure_id for figure in self.figures]
        if len(ids) != len(set(ids)):
            raise ValueError("figure ids must be unique")
        return self


def detect_code_revision(explicit: str | None = None) -> str:
    """Prefer an explicit revision, then the git HEAD SHA, then the package version."""
    if explicit:
        return explicit
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists():
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "--show-toplevel", "--verify", "HEAD"],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError:
            pass
        else:
            lines = completed.stdout.splitlines()
            if completed.returncode == 0 and len(lines) == 2 and Path(lines[0]).resolve() == root:
                return lines[1]
    from importlib.metadata import version

    return version("battery-research")


def packaged_prediction_recipe() -> dict[str, JsonValue]:
    """Return the documented Chen2020 current recipe used by this report path."""
    from battery.ml.adaptive import GRID
    from battery.tools.cell import EXAMPLE

    return {
        "mode": "spme",
        "fallback": "spme",
        "initial_soc": EXAMPLE.initial_soc,
        "temperature_c": EXAMPLE.temperature_c,
        "time_s": list(GRID),
        "current_a": list(EXAMPLE.current_a),
        "log_ratios": list(EXAMPLE.log_ratios),
        "include_fields": True,
        "source_example": "examples/prediction.json currents with physics SPMe",
    }


def voltage_comparison(
    predicted_v: Sequence[float], reference_v: Sequence[float]
) -> VoltageComparison:
    """Score SPMe voltage against the DFN reference on the shared grid."""
    return VoltageComparison.from_residuals(voltage_residuals_mv(predicted_v, reference_v))


def require_produced_figures(report: PredictionRunReport, claimed: Sequence[str]) -> None:
    """Refuse a claim for any figure id that this report did not produce."""
    produced = {figure.figure_id for figure in report.figures if figure.produced}
    missing = [figure_id for figure_id in claimed if figure_id not in produced]
    if missing:
        known = ", ".join(sorted(produced)) or "none"
        raise MissingFigureError(
            "report did not produce figure(s): "
            + ", ".join(missing)
            + f". Produced figures: {known}."
        )


def load_report(path: Path) -> PredictionRunReport:
    """Load and validate a prediction run report from JSON."""
    return PredictionRunReport.model_validate_json(path.read_text(encoding="utf-8"))


def inspection_preview_name(figure: FigureSpec) -> str:
    """Return the phone-preview filename a reviewer opens for a produced figure."""
    return Path(figure.filename).with_suffix(".jpg").name


def inspection_preview_files(report: PredictionRunReport) -> tuple[str, ...]:
    """List full-figure and panel phone-preview files for produced figures."""
    names: list[str] = []
    for figure in report.figures:
        if not figure.produced:
            continue
        names.append(inspection_preview_name(figure))
        names.extend(PANEL_PREVIEWS.get(figure.figure_id, ()))
    return tuple(names)


def _check_paths(directory: Path) -> None:
    """Check every registered slot, including missing, excluded or dangling links."""
    if directory.is_symlink():
        raise ValueError("report package must not use symbolic links")
    names = ["report.json", "report.md", *FIGURE_FILES.values()]
    names.extend(Path(name).with_suffix(".jpg").name for name in FIGURE_FILES.values())
    names.extend(name for panels in PANEL_PREVIEWS.values() for name in panels)
    for name in names:
        target = directory / name
        if target.is_symlink():
            raise ValueError("report package must not use symbolic links")
        if target.exists() and not target.is_file():
            raise ValueError(f"expected a regular file for {name}")


def verify_inspection_previews(directory: Path, report: PredictionRunReport) -> None:
    """Require phone-preview figures a reviewer can open without reading SVG markup."""
    _check_paths(directory)
    markdown = (directory / "report.md").read_text(encoding="utf-8")
    for name in inspection_preview_files(report):
        target = directory / name
        if not target.is_file():
            raise ValueError(f"phone-preview image is missing: {name}")
        with target.open("rb") as stream:
            if stream.read(3) != bytes.fromhex("ffd8ff"):
                raise ValueError(f"expected a JPEG header in {name}")
        if not re.search(r"!\[[^\]\n]*\]\(" + re.escape(name) + r"\)", markdown):
            raise ValueError(f"report.md does not embed phone-preview image {name}")


def verify_report_directory(directory: Path) -> PredictionRunReport:
    """Check required files, figure artifacts, and the report contract."""
    report_path = directory / "report.json"
    markdown_path = directory / "report.md"
    _check_paths(directory)
    if not report_path.is_file() or not markdown_path.is_file():
        raise ValueError("report directory must contain report.json and report.md")
    report = load_report(report_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    missing_fields = [name for name in REQUIRED_REPORT_FIELDS if name not in payload]
    if missing_fields:
        raise ValueError("report is missing fields: " + ", ".join(missing_fields))
    for figure in report.figures:
        target = directory / figure.filename
        if figure.produced:
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"produced figure file is missing: {figure.filename}")
            text = target.read_text(encoding="utf-8")
            if (
                "<svg" not in text
                or figure.x_unit not in figure.caption
                or figure.y_unit not in figure.caption
            ):
                raise ValueError(f"figure {figure.figure_id} is missing an SVG or unit caption")
        elif target.exists():
            raise ValueError(f"unproduced figure still has a file: {figure.filename}")
    if any((directory / name).exists() for name in inspection_preview_files(report)):
        verify_inspection_previews(directory, report)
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
    # Tiny residual spans or a step below one ULP must not stall a redraw.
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
        "  .region { font-size: 11px; fill: #000000; }",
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
    x_ticks: int = 6,
    y_ticks: int = 6,
    y_label_offset: float = 52.0,
) -> None:
    left, top, right, bottom = box
    parts.append(
        f'<rect x="{left}" y="{top}" width="{right - left}" height="{bottom - top}" '
        'fill="#ffffff" stroke="#000000" stroke-width="1"/>'
    )
    for tick in _ticks(x_domain, x_ticks):
        x = _scale(tick, x_domain, (left, right))
        parts.append(
            f'<line x1="{x:.2f}" y1="{bottom}" x2="{x:.2f}" y2="{bottom + 4}" stroke="#000000"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.2f}" y="{bottom + 16}" text-anchor="middle">'
            f"{_tick_text(tick)}</text>"
        )
    for tick in _ticks(y_domain, y_ticks):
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
    if y_label:
        parts.append(
            f'<text class="axis" transform="translate({left - y_label_offset:.2f} '
            f'{(top + bottom) / 2:.2f}) rotate(-90)" text-anchor="middle">{_xml(y_label)}</text>'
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


def render_protocol_current(time_s: Sequence[float], current_a: Sequence[float]) -> str:
    width, height = 520, 300
    box = (78.0, 28.0, 500.0, 230.0)
    x_domain = (time_s[0], time_s[-1])
    y_domain = _domain([*current_a, 0.0])
    parts = _svg_open(width, height, "Applied current protocol")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Time [s]",
        y_label="Current [A]",
    )
    _line_series(
        parts,
        time_s,
        current_a,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        color=CURRENT_COLOR,
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_voltage_overlay(
    time_s: Sequence[float], spme_v: Sequence[float], dfn_v: Sequence[float]
) -> str:
    width, height = 520, 300
    box = (78.0, 28.0, 500.0, 230.0)
    x_domain = (time_s[0], time_s[-1])
    y_domain = _domain([*spme_v, *dfn_v])
    parts = _svg_open(width, height, "SPMe and DFN terminal voltage")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Time [s]",
        y_label="Voltage [V]",
    )
    _line_series(
        parts, time_s, spme_v, box=box, x_domain=x_domain, y_domain=y_domain, color=SPME_COLOR
    )
    _line_series(
        parts,
        time_s,
        dfn_v,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        color=DFN_COLOR,
        dash="6 3",
    )
    parts.extend(
        [
            f'<line x1="360" y1="44" x2="384" y2="44" stroke="{SPME_COLOR}" '
            f'stroke-width="{LINE_WIDTH}"/>',
            '<text class="legend" x="390" y="48">SPMe</text>',
            f'<line x1="430" y1="44" x2="454" y2="44" stroke="{DFN_COLOR}" '
            f'stroke-width="{LINE_WIDTH}" stroke-dasharray="6 3"/>',
            '<text class="legend" x="460" y="48">DFN</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def render_voltage_residual(time_s: Sequence[float], residual_mv: Sequence[float]) -> str:
    width, height = 520, 300
    box = (78.0, 28.0, 500.0, 230.0)
    x_domain = (time_s[0], time_s[-1])
    y_domain = _domain([*residual_mv, 0.0])
    parts = _svg_open(width, height, "SPMe minus DFN voltage residual")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Time [s]",
        y_label="Residual [mV]",
    )
    zero_y = _scale(0.0, y_domain, (box[3], box[1]))
    parts.append(
        f'<line x1="{box[0]}" y1="{zero_y:.2f}" x2="{box[2]}" y2="{zero_y:.2f}" '
        'stroke="#94a3b8" stroke-dasharray="4 4"/>'
    )
    _line_series(
        parts,
        time_s,
        residual_mv,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        color=SPME_COLOR,
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_residual_histogram(residual_mv: Sequence[float]) -> str:
    width, height = 520, 300
    box = (78.0, 28.0, 500.0, 230.0)
    bins = 12
    low, high = min(residual_mv), max(residual_mv)
    if low == high:
        low -= 0.05
        high += 0.05
    width_mv = (high - low) / bins
    counts = [0] * bins
    for value in residual_mv:
        index = min(bins - 1, int((value - low) / width_mv))
        counts[index] += 1
    x_domain = (low, high)
    y_domain = (0.0, max(counts) * 1.15 or 1.0)
    parts = _svg_open(width, height, "Voltage residual histogram")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Residual [mV]",
        y_label="Sample count",
    )
    left, top, right, bottom = box
    bar_w = (right - left) / bins * 0.8
    for index, count in enumerate(counts):
        x0 = left + index * (right - left) / bins + (right - left) / bins * 0.1
        y = _scale(count, y_domain, (bottom, top))
        parts.append(
            f'<rect x="{x0:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bottom - y:.2f}" '
            f'fill="{SPME_COLOR}"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _cell_centers_um(start_um: float, thickness_um: float, count: int = 20) -> tuple[float, ...]:
    step = thickness_um / count
    return tuple(start_um + (index + 0.5) * step for index in range(count))


def _through_cell_x_um() -> dict[str, tuple[float, ...]]:
    anode = _cell_centers_um(0.0, CHEN2020_LN_UM)
    separator = _cell_centers_um(CHEN2020_LN_UM, CHEN2020_LS_UM)
    cathode = _cell_centers_um(CHEN2020_LN_UM + CHEN2020_LS_UM, CHEN2020_LP_UM)
    return {
        "negative": anode,
        "separator": separator,
        "positive": cathode,
        "electrolyte": anode + separator + cathode,
    }


def _mark_cell_regions(
    parts: list[str],
    box: tuple[float, float, float, float],
    x_domain: tuple[float, float],
) -> None:
    left, top, right, bottom = box
    boundaries = (CHEN2020_LN_UM, CHEN2020_LN_UM + CHEN2020_LS_UM)
    for boundary in boundaries:
        x = _scale(boundary, x_domain, (left, right))
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{bottom}" '
            f'stroke="{BOUNDARY_COLOR}" stroke-width="1"/>'
        )
    labels = (
        (CHEN2020_LN_UM / 2, "Anode"),
        (CHEN2020_LN_UM + CHEN2020_LS_UM / 2, "Sep."),
        (CHEN2020_LN_UM + CHEN2020_LS_UM + CHEN2020_LP_UM / 2, "Cathode"),
    )
    for x_um, label in labels:
        x = _scale(x_um, x_domain, (left, right))
        parts.append(
            f'<text class="region" x="{x:.2f}" y="{top + 12}" text-anchor="middle">{label}</text>'
        )


def _concat_electrolyte(fields: dict[str, Sequence[float]]) -> list[float]:
    return [
        *fields["Negative electrolyte concentration [mol.m-3]"],
        *fields["Separator electrolyte concentration [mol.m-3]"],
        *fields["Positive electrolyte concentration [mol.m-3]"],
    ]


def render_concentration_end_discharge(
    spme_fields: dict[str, Sequence[Sequence[float]]],
    dfn_fields: dict[str, Sequence[Sequence[float]]],
    sample_index: int,
) -> str:
    width, height = 780, 280
    parts = _svg_open(width, height, "Through-cell concentrations at 900 s under −1 A load")
    x_um = _through_cell_x_um()
    x_domain = (0.0, CHEN2020_LN_UM + CHEN2020_LS_UM + CHEN2020_LP_UM)
    panels = (
        (
            (68.0, 28.0, 236.0, 214.0),
            "Anode particle [mol.m-3]",
            x_um["negative"],
            list(spme_fields["Negative particle surface concentration [mol.m-3]"][sample_index]),
            list(dfn_fields["Negative particle surface concentration [mol.m-3]"][sample_index]),
        ),
        (
            (328.0, 28.0, 496.0, 214.0),
            "Cathode particle [mol.m-3]",
            x_um["positive"],
            list(spme_fields["Positive particle surface concentration [mol.m-3]"][sample_index]),
            list(dfn_fields["Positive particle surface concentration [mol.m-3]"][sample_index]),
        ),
        (
            (588.0, 28.0, 756.0, 214.0),
            "Electrolyte [mol.m-3]",
            x_um["electrolyte"],
            _concat_electrolyte(
                {name: spme_fields[name][sample_index] for name in CONCENTRATION_FIELDS[2:]}
            ),
            _concat_electrolyte(
                {name: dfn_fields[name][sample_index] for name in CONCENTRATION_FIELDS[2:]}
            ),
        ),
    )
    particle_values = [
        value for _box, _label, _xs, spme, dfn in panels[:2] for value in (*spme, *dfn)
    ]
    particle_domain = _domain(particle_values)
    for index, (box, y_label, xs, spme, dfn) in enumerate(panels):
        y_domain = particle_domain if index < 2 else _domain([*spme, *dfn])
        _axes(
            parts,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            x_label="x [µm]",
            y_label=y_label,
            x_ticks=5,
            y_label_offset=50.0,
        )
        _mark_cell_regions(parts, box, x_domain)
        _line_series(
            parts, xs, spme, box=box, x_domain=x_domain, y_domain=y_domain, color=SPME_COLOR
        )
        _line_series(
            parts,
            xs,
            dfn,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            color=DFN_COLOR,
            dash="6 3",
        )
    parts.extend(
        [
            f'<line x1="68" y1="14" x2="92" y2="14" stroke="{SPME_COLOR}" '
            f'stroke-width="{LINE_WIDTH}"/>',
            '<text class="legend" x="98" y="18">SPMe</text>',
            f'<line x1="140" y1="14" x2="164" y2="14" stroke="{DFN_COLOR}" '
            f'stroke-width="{LINE_WIDTH}" stroke-dasharray="6 3"/>',
            '<text class="legend" x="170" y="18">DFN</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def render_concentration_region_means(
    time_s: Sequence[float],
    spme_fields: dict[str, Sequence[Sequence[float]]],
    dfn_fields: dict[str, Sequence[Sequence[float]]],
) -> str:
    width, height = 520, 620
    parts = _svg_open(width, height, "Region-mean concentrations versus time")
    x_domain = (time_s[0], time_s[-1])
    panels = (
        (
            (78.0, 36.0, 500.0, 178.0),
            "Anode particle [mol.m-3]",
            CONCENTRATION_FIELDS[:1],
        ),
        (
            (78.0, 236.0, 500.0, 378.0),
            "Cathode particle [mol.m-3]",
            CONCENTRATION_FIELDS[1:2],
        ),
        (
            (78.0, 436.0, 500.0, 578.0),
            "Electrolyte [mol.m-3]",
            CONCENTRATION_FIELDS[2:],
        ),
    )
    dash = {
        CONCENTRATION_FIELDS[0]: "",
        CONCENTRATION_FIELDS[1]: "5 3",
        CONCENTRATION_FIELDS[2]: "",
        CONCENTRATION_FIELDS[3]: "5 3",
        CONCENTRATION_FIELDS[4]: "1.5 2",
    }
    panel_series = []
    for box, y_label, fields in panels:
        means = []
        series = []
        for field in fields:
            spme = [sum(row) / len(row) for row in spme_fields[field]]
            dfn = [sum(row) / len(row) for row in dfn_fields[field]]
            means.extend([*spme, *dfn])
            series.append((field, spme, dfn))
        panel_series.append((box, y_label, means, series))
    particle_domain = _domain([*panel_series[0][2], *panel_series[1][2]])
    for index, (box, y_label, means, series) in enumerate(panel_series):
        y_domain = particle_domain if index < 2 else _domain(means)
        _axes(
            parts,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            x_label="Time [s]",
            y_label=y_label,
        )
        left, top, right, bottom = box
        for field, spme, dfn in series:
            for values, color in ((spme, SPME_COLOR), (dfn, DFN_COLOR)):
                points = [
                    (
                        _scale(x, x_domain, (left, right)),
                        _scale(y, y_domain, (bottom, top)),
                    )
                    for x, y in zip(time_s, values, strict=True)
                ]
                dash_attr = f' stroke-dasharray="{dash[field]}"' if dash[field] else ""
                parts.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="{LINE_WIDTH}"'
                    f'{dash_attr} points="{_polyline(points)}"/>'
                )
    parts.extend(
        [
            f'<line x1="300" y1="18" x2="324" y2="18" stroke="{SPME_COLOR}" '
            f'stroke-width="{LINE_WIDTH}"/>',
            '<text class="legend" x="330" y="22">SPMe</text>',
            f'<line x1="370" y1="18" x2="394" y2="18" stroke="{DFN_COLOR}" '
            f'stroke-width="{LINE_WIDTH}"/>',
            '<text class="legend" x="400" y="22">DFN</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def _last_load_index(current_a: Sequence[float]) -> int:
    discharging = [index for index, current in enumerate(current_a) if current < 0]
    if not discharging:
        raise ValueError("recipe has no discharge sample")
    return discharging[-1]


def figure_catalog(
    *, produced: dict[str, bool], exclusion: dict[str, str]
) -> tuple[FigureSpec, ...]:
    specs = (
        (
            "protocol-current",
            "Applied current protocol",
            "Figure 1. Charging-positive current in A versus time in s for the Chen2020 "
            "rest, −1 A discharge and rest recipe. No samples were excluded.",
            "s",
            "A",
            "Synthetic explicit current recipe. Current is charging-positive.",
        ),
        (
            "voltage-overlay",
            "Terminal voltage overlay",
            "Figure 2. SPMe prediction and DFN reference terminal voltage in V versus time "
            "in s on the shared 81-point grid. DFN is a model reference, not a measurement.",
            "s",
            "V",
            "Chen2020 physics at 25 °C and 40% initial SOC. No measured voltage is plotted.",
        ),
        (
            "voltage-residual",
            "Voltage residual versus time",
            "Figure 3. Voltage residual in mV, defined as 1000 × (V_SPMe − V_DFN), versus "
            "time in s. Positive residual means SPMe voltage is higher than DFN.",
            "s",
            "mV",
            "Residuals use the shared prediction grid. DFN is the higher-fidelity reference.",
        ),
        (
            "residual-histogram",
            "Residual distribution",
            "Figure 4. Histogram of the 81 voltage residuals in mV. The vertical axis is "
            "sample count on the prediction grid.",
            "mV",
            "count",
            "All 81 grid samples are included. This is not a measured-error distribution.",
        ),
        (
            "concentration-end-discharge",
            "Concentration at the last full-load knot",
            "Figure 5. Through-thickness concentration in mol/m³ versus through-cell "
            "position x in µm at the last −1 A knot (900 s). The ramp to zero ends at 915 s. "
            "The first two panels show particle surface concentrations. Vertical lines "
            "mark the boundaries between the anode, separator and cathode.",
            "µm",
            "mol/m³",
            "SPMe particle-surface fields are through-thickness averages and appear flat. "
            "DFN resolves an electrode-thickness gradient.",
        ),
        (
            "concentration-region-means",
            "Region-mean concentration versus time",
            "Figure 6. Mean concentration in mol/m³ versus time in s across 20 cell centers per region. "
            "Both models use solid lines for anode particle surfaces and dashed lines for "
            "cathode particle surfaces. Black denotes SPMe and red denotes DFN. "
            "In the electrolyte panel, solid, dashed and dotted traces identify the anode, "
            "separator and cathode, respectively.",
            "s",
            "mol/m³",
            "Means hide through-thickness structure that Figure 5 shows at one time.",
        ),
    )
    figures = []
    for figure_id, title, caption, x_unit, y_unit, applicability in specs:
        is_produced = produced.get(figure_id, False)
        figures.append(
            FigureSpec(
                figure_id=figure_id,
                filename=FIGURE_FILES[figure_id],
                title=title,
                caption=caption,
                x_unit=x_unit,
                y_unit=y_unit,
                applicability=applicability,
                produced=is_produced,
                exclusion_reason=None if is_produced else exclusion[figure_id],
            )
        )
    return tuple(figures)


def render_report_markdown(report: PredictionRunReport, directory: Path | None = None) -> str:
    """Render a human-readable report that cites only produced figures."""
    lines = [
        f"# {report.title}",
        "",
        report.results.get("summary", ""),
        "",
        "## Review",
        "",
        "Open the produced figure files in this package, read each caption and units,",
        "and check the recorded scores. Review is inspection of those files.",
        "",
        "## What ran",
        "",
    ]
    for step in report.what_ran:
        lines.append(f"{step.order}. **{step.name}.** {step.detail}")
    recipe = report.recipe_identity
    lines.extend(
        [
            "",
            "## Inputs and recipe",
            "",
            f"- Recipe: `{recipe.protocol_id}` revision {recipe.revision} from {recipe.source}.",
            f"- Samples: {recipe.sample_count} over {recipe.duration_s:g} s.",
            f"- Current convention: {recipe.current_convention}.",
            "- Catalog dataset: none. The run used an explicit synthetic Chen2020 recipe.",
            f"- Code revision: `{report.code_revision}`.",
            "",
            "## Method settings",
            "",
            "```json",
            json.dumps(report.method_settings, indent=2, sort_keys=True),
            "```",
            "",
            "## Diagnostics and fallbacks",
            "",
        ]
    )
    if report.diagnostics:
        for warning in report.diagnostics:
            lines.append(f"- `{warning.code}` ({warning.severity}): {warning.message}")
    else:
        lines.append("- No diagnostics.")
    if report.fallbacks:
        for reason in report.fallbacks:
            lines.append(f"- Fallback: {reason}")
    else:
        lines.append("- No fallback was reported.")
    results = report.results
    lines.extend(["", "## Results", ""])
    for key, name in (("spme", "SPMe"), ("dfn", "DFN")):
        used = results.get(f"{key}_used")
        status = results.get(f"{key}_status", "unknown")
        if used:
            lines.append(f"- {name} returned engine `{used}` with status `{status}`.")
        else:
            lines.append(f"- {name} returned no prediction (`{status}`).")
        end = results.get(f"{key}_end_voltage_v")
        if end is not None:
            lines.append(f"- {name} final voltage was {end:.6f} V.")
    if all(results.get(k) is not None for k in ("rmse_mv", "bias_mv", "max_absolute_mv")):
        lines.extend(
            [
                f"- Voltage RMSE was {results['rmse_mv']:.4f} mV.",
                f"- Voltage bias was {results['bias_mv']:.4f} mV.",
                f"- Peak absolute residual was {results['max_absolute_mv']:.4f} mV.",
            ]
        )
    else:
        lines.append("- No paired voltage comparison was available.")
    lines.extend(["", "## Figures", ""])
    for figure in report.figures:
        if figure.produced:
            preview_name = inspection_preview_name(figure)
            image_name = (
                preview_name
                if directory is not None and (directory / preview_name).is_file()
                else figure.filename
            )
            lines.extend(
                [
                    f"### {figure.title}",
                    "",
                    f"![{figure.title}]({image_name})",
                    "",
                    figure.caption,
                    "",
                    f"Units: {figure.x_unit}, {figure.y_unit}.",
                    "",
                    f"Applicability: {figure.applicability}",
                    "",
                ]
            )
            if directory is not None:
                for panel in PANEL_PREVIEWS.get(figure.figure_id, ()):
                    if (directory / panel).is_file():
                        lines.extend([f"![{panel}]({panel})", ""])
        else:
            lines.extend(
                [
                    f"### {figure.title}",
                    "",
                    f"Not produced. {figure.exclusion_reason}",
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
    return "\n".join(str(line) for line in lines) + references(report.citations)


def _provenance_dump(provenance: AnalysisProvenance | None) -> dict[str, JsonValue]:
    if provenance is None:
        return {}
    return provenance.model_dump(mode="json")


def build_prediction_report(
    output_dir: Path, *, code_revision: str | None = None
) -> PredictionRunReport:
    """Run the packaged SPMe prediction, DFN reference, figures, and report files."""
    _check_paths(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    from battery.tools.cell import PredictionRequest, predict_cell

    revision = detect_code_revision(code_revision)
    recipe = packaged_prediction_recipe()
    request = PredictionRequest(
        mode="spme",
        initial_soc=float(recipe["initial_soc"]),
        temperature_c=float(recipe["temperature_c"]),
        time_s=tuple(recipe["time_s"]),
        current_a=tuple(recipe["current_a"]),
        include_fields=True,
    )
    reference_request = request.model_copy(update={"mode": "dfn"})
    spme_result = predict_cell(request, code_revision=revision)
    dfn_result = predict_cell(reference_request, code_revision=revision)
    diagnostics = spme_result.diagnostics + dfn_result.diagnostics
    fallbacks = ()
    if spme_result.prediction is not None:
        fallbacks += spme_result.prediction.fallback_reasons
    if dfn_result.prediction is not None:
        fallbacks += dfn_result.prediction.fallback_reasons

    produced = {figure_id: False for figure_id in FIGURE_FILES}
    exclusion = {
        figure_id: "The prediction or reference trajectory was unavailable."
        for figure_id in FIGURE_FILES
    }
    time_s = tuple(recipe["time_s"])
    current_a = tuple(recipe["current_a"])
    protocol_svg = render_protocol_current(time_s, current_a)
    (output_dir / FIGURE_FILES["protocol-current"]).write_text(protocol_svg, encoding="utf-8")
    produced["protocol-current"] = True

    results: dict[str, JsonValue] = {
        "spme_status": spme_result.status,
        "dfn_status": dfn_result.status,
        "spme_used": None if spme_result.prediction is None else spme_result.prediction.used,
        "dfn_used": None if dfn_result.prediction is None else dfn_result.prediction.used,
    }
    trajectories: dict[str, JsonValue] = {
        "time_s": list(time_s),
        "current_a": list(current_a),
    }

    sample_index = _last_load_index(current_a)
    results["last_full_load_time_s"] = time_s[sample_index]
    results["end_discharge_time_s"] = time_s[sample_index + 1]
    voltages = {}
    fields = {}
    for mode, pred in (("spme", spme_result.prediction), ("dfn", dfn_result.prediction)):
        if pred is None or pred.time_s != time_s or pred.used != mode:
            continue
        if len(pred.voltage_v) == len(time_s):
            voltages[mode] = pred.voltage_v
            results[f"{mode}_start_voltage_v"] = pred.voltage_v[0]
            results[f"{mode}_end_voltage_v"] = pred.voltage_v[-1]
            trajectories[f"{mode}_voltage_v"] = list(pred.voltage_v)
        values = pred.concentrations_mol_m3 or {}
        if all(
            len(values.get(key, ())) == len(time_s) and all(len(row) == 20 for row in values[key])
            for key in CONCENTRATION_FIELDS
        ):
            fields[mode] = values
            trajectories[f"{mode}_concentrations_mol_m3"] = {
                name: [list(row) for row in rows] for name, rows in values.items()
            }

    figures = {}
    notes = []
    if len(voltages) == 2:
        residuals = voltage_residuals_mv(voltages["spme"], voltages["dfn"])
        scores = VoltageComparison.from_residuals(residuals)
        trajectories["residual_mv"] = residuals
        results.update(scores.model_dump(mode="json"))
        figures["voltage-overlay"] = render_voltage_overlay(
            time_s, voltages["spme"], voltages["dfn"]
        )
        figures["voltage-residual"] = render_voltage_residual(time_s, residuals)
        figures["residual-histogram"] = render_residual_histogram(residuals)
        notes.append("Computed SPMe − DFN residuals for all 81 voltage samples.")
    else:
        notes.append("Skipped voltage comparison because paired voltage samples were unavailable.")

    if len(fields) == 2:
        figures["concentration-end-discharge"] = render_concentration_end_discharge(
            fields["spme"], fields["dfn"], sample_index
        )
        figures["concentration-region-means"] = render_concentration_region_means(
            time_s, fields["spme"], fields["dfn"]
        )
        notes.append("Plotted the five concentration fields.")
    else:
        reason = "The paired concentration fields were missing or incomplete."
        exclusion["concentration-end-discharge"] = exclusion["concentration-region-means"] = reason
        notes.append(reason)

    for figure_id, svg in figures.items():
        (output_dir / FIGURE_FILES[figure_id]).write_text(svg, encoding="utf-8")
        produced[figure_id] = True
    results["summary"] = " ".join(notes)
    report = PredictionRunReport(
        citations=tuple(
            dict.fromkeys(
                c
                for r in (spme_result, dfn_result)
                if r.prediction and r.provenance
                for c in r.provenance.citations
            )
        ),
        run_id=sha256(
            json.dumps(
                {"recipe": recipe, "code_revision": revision},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16],
        title="Chen2020 SPMe prediction versus DFN reference",
        what_ran=(
            ReportStep(
                order=1,
                name="Load recipe",
                detail=(
                    "Used the packaged Chen2020 current at 40% initial SOC and 25 °C. "
                    "Current ramps to −1 A at 15 s, holds through 900 s and returns "
                    "to zero at 915 s."
                ),
            ),
            ReportStep(
                order=2,
                name="Request SPMe prediction",
                detail=(
                    "Called predict_cell with mode=spme, include_fields=true and nominal "
                    f"Chen2020 parameters. The solver returned {spme_result.status}."
                ),
            ),
            ReportStep(
                order=3,
                name="Request DFN reference",
                detail=(
                    "Called predict_cell with mode=dfn on the same recipe. "
                    f"The solver returned {dfn_result.status}."
                ),
            ),
            ReportStep(
                order=4,
                name="Assemble available results",
                detail=f"Wrote {sum(produced.values())} of {len(produced)} figures including the current protocol.",
            ),
        ),
        inputs={
            "spme_request": request.model_dump(mode="json"),
            "dfn_request": reference_request.model_dump(mode="json"),
        },
        method_settings={
            "tool": "predict_cell",
            "primary_mode": "spme",
            "reference_mode": "dfn",
            "include_fields": True,
            "initial_soc": request.initial_soc,
            "temperature_c": request.temperature_c,
            "log_ratios": list(request.log_ratios),
            "method_version": request.method_version,
        },
        recipe_identity=RecipeIdentity(
            protocol_id="prediction",
            revision=1,
            source="examples/prediction.json",
            sample_count=len(time_s),
            duration_s=float(time_s[-1]),
        ),
        code_revision=revision,
        diagnostics=diagnostics,
        fallbacks=fallbacks,
        results=results,
        figures=figure_catalog(produced=produced, exclusion=exclusion),
        applicability=(
            "The chemistry is nominal Chen2020 SPMe and DFN at 25 °C.",
            "The current recipe is synthetic and explicit. No catalog dataset was read.",
            "DFN is a model reference for residuals. It is not a laboratory measurement.",
            "Particle-surface concentrations from SPMe are through-thickness averages.",
        ),
        exclusions=(
            "Measured cell voltage was not available for this first report path.",
            "Learned corrected, coupled, and solid modes were not requested.",
            *(
                f"{name} was unavailable."
                for name, available in (
                    ("Paired voltage", len(voltages) == 2),
                    ("Paired concentration", len(fields) == 2),
                )
                if not available
            ),
        ),
        provenance={
            "spme": _provenance_dump(spme_result.provenance),
            "dfn": _provenance_dump(dfn_result.provenance),
            "spme_weights_sha256": spme_result.weights_sha256,
            "dfn_weights_sha256": dfn_result.weights_sha256,
        },
        trajectories=trajectories,
    )
    markdown = render_report_markdown(report, output_dir)
    (output_dir / "report.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(markdown, encoding="utf-8")
    return report


def redraw_figures_from_report(directory: Path) -> PredictionRunReport:
    """Redraw SVG figures from a recorded report without changing scores or trajectories."""
    _check_paths(directory)
    report = load_report(directory / "report.json")
    data = report.trajectories
    # Only read inputs for figures declared produced. Render the complete batch
    # before touching existing plots so an incomplete record cannot mix revisions.
    render = {
        "protocol-current": lambda: render_protocol_current(data["time_s"], data["current_a"]),
        "voltage-overlay": lambda: render_voltage_overlay(
            data["time_s"], data["spme_voltage_v"], data["dfn_voltage_v"]
        ),
        "voltage-residual": lambda: render_voltage_residual(data["time_s"], data["residual_mv"]),
        "residual-histogram": lambda: render_residual_histogram(data["residual_mv"]),
        "concentration-end-discharge": lambda: render_concentration_end_discharge(
            data["spme_concentrations_mol_m3"],
            data["dfn_concentrations_mol_m3"],
            _last_load_index(data["current_a"]),
        ),
        "concentration-region-means": lambda: render_concentration_region_means(
            data["time_s"], data["spme_concentrations_mol_m3"], data["dfn_concentrations_mol_m3"]
        ),
    }
    try:
        figures = {f.filename: render[f.figure_id]() for f in report.figures if f.produced}
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("missing trajectory inputs for a produced figure") from exc
    # Replace entries instead of writing through links to existing files.
    with TemporaryDirectory(dir=directory) as temporary:
        for name, svg in figures.items():
            (Path(temporary) / name).write_text(svg, encoding="utf-8")
        for name in figures:
            (Path(temporary) / name).replace(directory / name)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Empty directory for the report package")
    parser.add_argument("--code-revision", help="Override the recorded code revision")
    args = parser.parse_args(argv)
    report = build_prediction_report(args.output_dir, code_revision=args.code_revision)
    verify_report_directory(args.output_dir)
    print(args.output_dir / "report.md")
    print(f"produced figures: {sum(figure.produced for figure in report.figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
