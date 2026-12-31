"""Inspectable voltage report for LG M50 transfer cells 03 and 04.

The source CSVs stay outside the package. This caller resolves the
verified files, replays the frozen cell 02 calibration and residual, then
writes figures from the returned trajectories.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import Field, JsonValue, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.provenance import Citation
from battery.science.voltage import voltage_residuals_mv
from battery.simulation.calibration import FULL, CellCurve, Discharge, withdrawn_ah
from battery.tools.citations import citations, references
from battery.tools.run_report import detect_code_revision
from benchmarks.m50_data import DOI, HASHES, read_cell

REPORT_SCHEMA = "lg-m50-transfer-report.v1"
SNAPSHOT = Path("docs/evidence/lg-m50-transfer")
TRANSFER_CELLS = ("03", "04")
TRANSFER_STEPS = (7, 12)
DATA_CREDIT = (
    "Chang-Hui Chen, Ferran Brosa Planella, Kieran O'Regan, Dominika Gastol, "
    "W. Dhammika Widanage and Emma Kendrick published the "
    f"[LG M50 experimental data](https://doi.org/{DOI}) under "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
    "The report includes selected discharge currents with reversed sign, times relative "
    "to the first loaded sample and voltage samples from the scoring windows."
)
LOAD_A = {7: 0.5, 12: 2.5}
CONDITIONS = tuple((cell, step) for cell in TRANSFER_CELLS for step in TRANSFER_STEPS)
MEASURED_COLOR = "#000000"
CALIBRATED_COLOR = "#0072B2"
NOMINAL_COLOR = "#D55E00"
RESIDUAL_COLOR = "#009E73"
PRIOR_COLOR = "#0072B2"
CURRENT_COLOR = "#009E73"
REQUIRED_REPORT_FIELDS = (
    "schema_version",
    "run_id",
    "title",
    "what_ran",
    "inputs",
    "method_settings",
    "code_revision",
    "diagnostics",
    "fallbacks",
    "results",
    "figures",
    "applicability",
    "exclusions",
    "provenance",
    "trajectories",
)


class MissingFigureError(ValueError):
    """A narrative or check claimed a figure that this report did not produce."""


class ReportStep(DomainModel):
    """One executed step in the transfer report path."""

    order: int = Field(ge=1, strict=True)
    name: NonBlankText
    detail: NonBlankText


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
        expected = FIGURE_FILES.get(self.figure_id)
        if expected != self.filename:
            raise ValueError("expected a registered figure ID and matching filename")
        if "/" in self.filename or self.filename.startswith("."):
            raise ValueError("figure filenames must stay inside the report directory")
        if self.produced and self.exclusion_reason is not None:
            raise ValueError("a produced figure cannot carry an exclusion reason")
        if not self.produced and self.exclusion_reason is None:
            raise ValueError("an unproduced figure needs an exclusion reason")
        return self


class TransferReport(DomainModel):
    """Human- and agent-readable record of the LG M50 transfer comparison."""

    citations: tuple[Citation, ...] = ()
    schema_version: Literal["lg-m50-transfer-report.v1"] = REPORT_SCHEMA
    run_id: NonBlankText
    title: NonBlankText
    what_ran: tuple[ReportStep, ...]
    inputs: dict[str, JsonValue]
    method_settings: dict[str, JsonValue]
    code_revision: NonBlankText
    diagnostics: tuple[NonBlankText, ...] = ()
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
        if set(ids) != set(FIGURE_FILES):
            raise ValueError("every registered figure must be produced or explicitly excluded")
        return self


def _condition_key(cell: str, step: int) -> str:
    return f"c{cell}-s{step:02d}"


def _figure_id(kind: str, cell: str | None = None, step: int | None = None) -> str:
    if cell is None or step is None:
        return kind
    return f"{kind}-{_condition_key(cell, step)}"


def _figure_filename(figure_id: str, index: int) -> str:
    return f"fig{index:02d}-{figure_id}.svg"


def _registered_figures() -> dict[str, str]:
    files: dict[str, str] = {}
    index = 1
    overview = (
        "cal-voltage-overview",
        "cal-residual-overview",
        "dyn-voltage-overview",
        "dyn-residual-overview",
    )
    for figure_id in overview:
        files[figure_id] = _figure_filename(figure_id, index)
        index += 1
    kinds = (
        "current",
        "cal-voltage",
        "cal-residual",
        "cal-histogram",
        "dyn-voltage",
        "dyn-residual",
        "dyn-histogram",
    )
    for cell, step in CONDITIONS:
        for kind in kinds:
            figure_id = _figure_id(kind, cell, step)
            files[figure_id] = _figure_filename(figure_id, index)
            index += 1
    return files


FIGURE_FILES = _registered_figures()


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


def _ticks(domain: tuple[float, float], count: int = 5) -> tuple[float, ...]:
    start, stop = domain
    if count < 2:
        return (start, stop)
    step = (stop - start) / (count - 1)
    return tuple(start + index * step for index in range(count))


def _svg_open(width: int, height: int, label: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_xml(label)}">',
        "<style>",
        "  text { font-family: Helvetica, Arial, sans-serif; fill: #111827; }",
        "  .axis { font-size: 16px; }",
        "  .tick { font-size: 13px; fill: #111827; }",
        "  .legend { font-size: 13px; }",
        "  .panel { font-size: 13px; font-weight: 600; }",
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
    x_digits: int = 1,
    y_digits: int = 2,
) -> None:
    left, top, right, bottom = box
    parts.append(
        f'<rect x="{left}" y="{top}" width="{right - left}" height="{bottom - top}" '
        'fill="#ffffff" stroke="#111827"/>'
    )
    for tick in _ticks(x_domain):
        x = _scale(tick, x_domain, (left, right))
        parts.append(
            f'<line x1="{x:.2f}" y1="{bottom}" x2="{x:.2f}" y2="{bottom + 5}" stroke="#111827"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.2f}" y="{bottom + 20}" text-anchor="middle">'
            f"{tick:.{x_digits}f}</text>"
        )
    for tick in _ticks(y_domain):
        y = _scale(tick, y_domain, (bottom, top))
        parts.append(
            f'<line x1="{left - 5}" y1="{y:.2f}" x2="{left}" y2="{y:.2f}" stroke="#111827"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 8}" y="{y + 4:.2f}" text-anchor="end">'
            f"{tick:.{y_digits}f}</text>"
        )
    parts.append(
        f'<text class="axis" x="{(left + right) / 2:.2f}" y="{bottom + 42}" '
        f'text-anchor="middle">{_xml(x_label)}</text>'
    )
    if y_label:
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
    width: float = 2.2,
    dash: str | None = None,
) -> None:
    left, top, right, bottom = box
    points = [
        (_scale(x, x_domain, (left, right)), _scale(y, y_domain, (bottom, top)))
        for x, y in zip(xs, ys, strict=True)
    ]
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} '
        f'points="{_polyline(points)}"/>'
    )


def _legend(
    parts: list[str],
    items: Sequence[tuple[str, str]],
    *,
    x: float,
    y: float,
    horizontal: bool = False,
    styled: bool = False,
) -> None:
    cursor_x = x
    cursor_y = y
    for color, label in items:
        dash = _series_dash(label) if styled else None
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{cursor_x:.1f}" y1="{cursor_y:.1f}" x2="{cursor_x + 22:.1f}" '
            f'y2="{cursor_y:.1f}" stroke="{color}" stroke-width="2.4"{dash_attr}/>'
        )
        parts.append(
            f'<text class="legend" x="{cursor_x + 28:.1f}" y="{cursor_y + 4:.1f}">'
            f"{_xml(label)}</text>"
        )
        if horizontal:
            cursor_x += 28 + 8 * len(label) + 16
        else:
            cursor_y += 16


def render_current(time_h: Sequence[float], current_a: Sequence[float]) -> str:
    width, height = 520, 320
    box = (78.0, 28.0, 500.0, 250.0)
    x_domain = (time_h[0], time_h[-1])
    y_domain = _domain(current_a)
    parts = _svg_open(width, height, "Measured discharge current")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Time [h]",
        y_label="Current [A]",
        x_digits=1,
        y_digits=4,
    )
    _line_series(
        parts,
        time_h,
        current_a,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        color=CURRENT_COLOR,
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _series_dash(label: str) -> str | None:
    if label == "Calibrated SPMe":
        return "8 4"
    if label == "Frozen residual":
        return "2 3"
    return None


def _draw_order(
    series: Sequence[tuple[str, str, Sequence[float]]],
) -> list[tuple[str, str, Sequence[float]]]:
    rank = {
        "Nominal SPMe": 0,
        "Measured": 1,
        "Frozen residual": 2,
        "Calibrated SPMe": 3,
    }
    return sorted(series, key=lambda item: rank.get(item[1], 1))


def render_voltage(
    time: Sequence[float],
    series: Sequence[tuple[str, str, Sequence[float]]],
    *,
    x_label: str,
    x_digits: int,
) -> str:
    width, height = 520, 376
    box = (78.0, 20.0, 500.0, 242.0)
    values = [value for _, _, ys in series for value in ys]
    x_domain = (time[0], time[-1])
    y_domain = _domain(values)
    parts = _svg_open(width, height, "Measured and predicted terminal voltage")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label=x_label,
        y_label="Voltage [V]",
        x_digits=x_digits,
        y_digits=3,
    )
    for color, label, ys in _draw_order(series):
        width_px = 2.6 if label in {"Calibrated SPMe", "Frozen residual"} else 2.2
        _line_series(
            parts,
            time,
            ys,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            color=color,
            width=width_px,
            dash=_series_dash(label),
        )
    items = [(color, label) for color, label, _ in series]
    if len(items) > 3:
        _legend(parts, items[:2], x=78.0, y=332.0, horizontal=True, styled=True)
        _legend(parts, items[2:], x=78.0, y=352.0, horizontal=True, styled=True)
    else:
        _legend(parts, items, x=78.0, y=342.0, horizontal=True, styled=True)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_residual(
    time: Sequence[float],
    series: Sequence[tuple[str, str, Sequence[float]]],
    *,
    x_label: str,
    x_digits: int,
) -> str:
    width, height = 520, 360
    box = (78.0, 20.0, 500.0, 242.0)
    values = [0.0, *[value for _, _, ys in series for value in ys]]
    x_domain = (time[0], time[-1])
    y_domain = _domain(values)
    parts = _svg_open(width, height, "Voltage residual against measured voltage")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label=x_label,
        y_label="Residual [mV]",
        x_digits=x_digits,
        y_digits=1,
    )
    zero_y = _scale(0.0, y_domain, (box[3], box[1]))
    parts.append(
        f'<line x1="{box[0]}" y1="{zero_y:.2f}" x2="{box[2]}" y2="{zero_y:.2f}" '
        'stroke="#6b7280" stroke-dasharray="4 4"/>'
    )
    for color, _label, ys in series:
        _line_series(parts, time, ys, box=box, x_domain=x_domain, y_domain=y_domain, color=color)
    _legend(
        parts,
        [(color, label) for color, label, _ in series],
        x=78.0,
        y=338.0,
        horizontal=True,
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_histogram(residual_mv: Sequence[float], *, color: str) -> str:
    width, height = 520, 320
    box = (78.0, 28.0, 500.0, 250.0)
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
    parts = _svg_open(width, height, "Residual distribution")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Residual [mV]",
        y_label="Sample count",
        x_digits=2,
        y_digits=0,
    )
    left, _top, right, bottom = box
    bar_w = (right - left) / bins * 0.8
    for index, count in enumerate(counts):
        x0 = left + index * (right - left) / bins + (right - left) / bins * 0.1
        y = _scale(count, y_domain, (bottom, box[1]))
        parts.append(
            f'<rect x="{x0:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bottom - y:.2f}" '
            f'fill="{color}"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_overview(
    panels: Sequence[tuple[str, Sequence[float], Sequence[tuple[str, str, Sequence[float]]]]],
    *,
    x_label: str,
    y_label: str,
    x_digits: int,
    y_digits: int,
    zero_line: bool = False,
) -> str:
    width, height = 720, 620
    parts = _svg_open(width, height, y_label)
    boxes = (
        (70.0, 36.0, 340.0, 230.0),
        (430.0, 36.0, 700.0, 230.0),
        (70.0, 310.0, 340.0, 504.0),
        (430.0, 310.0, 700.0, 504.0),
    )
    legend_items: list[tuple[str, str]] = []
    for (label, time, series), box in zip(panels, boxes, strict=True):
        values = [value for _, _, ys in series for value in ys]
        if zero_line:
            values.append(0.0)
        x_domain = (time[0], time[-1])
        y_domain = _domain(values)
        left, top, _right, _bottom = box
        parts.append(f'<text class="panel" x="{left:.1f}" y="{top - 8:.1f}">{_xml(label)}</text>')
        _axes(
            parts,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            x_label=x_label,
            y_label=y_label,
            x_digits=x_digits,
            y_digits=y_digits,
        )
        if zero_line:
            zero_y = _scale(0.0, y_domain, (box[3], box[1]))
            parts.append(
                f'<line x1="{box[0]}" y1="{zero_y:.2f}" x2="{box[2]}" y2="{zero_y:.2f}" '
                'stroke="#6b7280" stroke-dasharray="4 4"/>'
            )
        voltage_panel = y_label.startswith("Voltage")
        draw_series = _draw_order(series) if voltage_panel else list(series)
        for color, name, ys in draw_series:
            width_px = (
                2.4 if voltage_panel and name in {"Calibrated SPMe", "Frozen residual"} else 2.0
            )
            _line_series(
                parts,
                time,
                ys,
                box=box,
                x_domain=x_domain,
                y_domain=y_domain,
                color=color,
                width=width_px,
                dash=_series_dash(name) if voltage_panel else None,
            )
        for color, name, _ys in series:
            if (color, name) not in legend_items:
                legend_items.append((color, name))
    _legend(
        parts,
        legend_items,
        x=70.0,
        y=590.0,
        horizontal=True,
        styled=y_label.startswith("Voltage"),
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def require_produced_figures(report: TransferReport, claimed: Sequence[str]) -> None:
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


def load_report(path: Path) -> TransferReport:
    """Load and validate a transfer report from JSON."""
    return TransferReport.model_validate_json(path.read_text(encoding="utf-8"))


def verify_report_directory(directory: Path) -> TransferReport:
    """Check required files, figure artifacts, and the report contract."""
    report_path = directory / "report.json"
    markdown_path = directory / "report.md"
    if directory.is_symlink() or report_path.is_symlink() or markdown_path.is_symlink():
        raise ValueError("report package must not use symbolic links")
    if not report_path.is_file() or not markdown_path.is_file():
        raise ValueError("report directory must contain report.json and report.md")
    report = load_report(report_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    missing_fields = [name for name in REQUIRED_REPORT_FIELDS if name not in payload]
    if missing_fields:
        raise ValueError("report is missing fields: " + ", ".join(missing_fields))
    for figure in report.figures:
        target = directory / figure.filename
        if target.is_symlink():
            raise ValueError("figure must not be a symbolic link")
        if figure.produced:
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"produced figure file is missing: {figure.filename}")
            text = target.read_text(encoding="utf-8")
            if "<svg" not in text or 'class="title"' in text:
                raise ValueError(f"figure {figure.figure_id} is missing a compact SVG")
            if figure.x_unit not in figure.caption or figure.y_unit not in figure.caption:
                raise ValueError(f"figure {figure.figure_id} is missing a unit caption")
        elif target.exists():
            raise ValueError(f"unproduced figure still has a file: {figure.filename}")
    return report


def _align(
    time_s: Sequence[float], grid_s: Sequence[float], values: Sequence[float]
) -> list[float]:
    return [float(v) for v in np.interp(time_s, grid_s, values)]


def _hours(time_s: Sequence[float]) -> list[float]:
    return [t / 3600.0 for t in time_s]


def _panel_label(cell: str, step: int) -> str:
    return f"Cell {cell}, {LOAD_A[step]:.1f} A"


def _load_measured(directory: Path, download: bool) -> dict[str, dict[int, Discharge]]:
    traces = {}
    for cell in TRANSFER_CELLS:
        path = directory / f"LGM50_cell{cell}.csv"
        if not path.is_file() and not download:
            raise FileNotFoundError(
                f"measured LG M50 cell {cell} trace is missing at {path}. "
                "Fetch the Chen et al. Maccor files before plotting measured voltage."
            )
        traces[cell] = read_cell(directory, cell, download)
    return traces


def _frozen_curve() -> CellCurve:
    from battery.tools.cell import calibrated_example

    curve = calibrated_example().cell_calibration
    if curve is None:
        raise ValueError("packaged calibrated example has no cell 02 curve")
    if curve.curve.cell_id != "LGM50_cell02" or curve.curve.source_sha256 != HASHES["02"]:
        raise ValueError("calibration must come from the verified cell 02 file")
    return curve.curve


def _calibrate_row(trace: Discharge, curve: CellCurve) -> dict[str, JsonValue]:
    from battery.ml.replay import VoltageSamples, score_voltage
    from battery.tools.cell import PredictionRequest, predict_cell

    charge = withdrawn_ah(trace.time_s, trace.current_a)
    time = np.asarray(trace.time_s)
    take = (charge >= 0.5) & (charge <= 4)
    samples = VoltageSamples(time_s=time[take], voltage_v=np.asarray(trace.voltage_v)[take])
    end = int(np.searchsorted(charge, 4.01))
    if end >= len(time):
        raise ValueError("discharge does not cover evaluation interval")
    knots = np.linspace(0, time[end], 401)
    profile = dict(
        time_s=knots,
        current_a=np.interp(knots, time, trace.current_a),
        temperature_c=trace.temperature_c,
    )
    calibrated = predict_cell(
        PredictionRequest(
            **profile,
            rested_voltage_v=trace.rested_voltage_v,
            rest_s=trace.rest_s,
            cell_calibration=dict(
                curve=curve,
                use_ocv=True,
                use_resistance=True,
                allow_rate_extrapolation=False,
            ),
        )
    )
    nominal = predict_cell(PredictionRequest(**profile, initial_soc=FULL))
    if calibrated.prediction is None or nominal.prediction is None:
        raise ValueError("calibrated or nominal SPMe prediction failed")
    if calibrated.prediction.applied_calibration is None:
        raise ValueError("calibrated SPMe prediction did not apply calibration")
    cal_v = _align(samples.time_s, calibrated.prediction.time_s, calibrated.prediction.voltage_v)
    nom_v = _align(samples.time_s, nominal.prediction.time_s, nominal.prediction.voltage_v)
    measured = [float(v) for v in samples.voltage_v]
    return {
        "count": len(measured),
        "time_s": [float(v) for v in samples.time_s],
        "measured_v": measured,
        "calibrated_v": cal_v,
        "nominal_v": nom_v,
        "calibrated": score_voltage(
            samples, calibrated.prediction.time_s, calibrated.prediction.voltage_v
        ).model_dump(),
        "nominal": score_voltage(
            samples, nominal.prediction.time_s, nominal.prediction.voltage_v
        ).model_dump(),
        "status": calibrated.status,
        "diagnostics": [item.message for item in calibrated.diagnostics],
        "applied": calibrated.prediction.applied_calibration.model_dump(),
    }


def _dynamics_row(trace: Discharge, curve: CellCurve) -> dict[str, JsonValue]:
    from battery.ml.measured_dynamics import start
    from battery.ml.replay import score_voltage
    from battery.tools.measured import MeasuredRequest, predict_measured
    from benchmarks.measured_dynamics import prior_score

    drive, samples = start(trace)
    request = MeasuredRequest(
        family="LG_M50",
        mode="dynamic",
        time_s=drive.program.time_s,
        current_a=drive.program.current_a,
        initial_soc=drive.initial_soc,
        temperature_c=drive.temperature_c,
        preceding_rest_s=drive.preceding_rest_s,
    )
    result = predict_measured(request)
    if result.prediction is None:
        raise ValueError("frozen residual prediction failed")
    if result.prediction.used != "dynamic":
        raise ValueError("frozen residual fell back to nominal SPMe")
    measured = [float(v) for v in samples.voltage_v]
    dynamic_v = [float(v) for v in result.prediction.voltage_v]
    spme_v = [float(v) for v in result.prediction.spme_v]
    prior = prior_score(curve, drive, trace.rested_voltage_v, samples)
    from battery.simulation.calibration import CalibrationOptions, calibrated_program
    from battery.simulation.models import SimulationSpec
    from battery.simulation.solver import Simulator

    soc = curve.initial_soc(trace.rested_voltage_v)
    adjusted, shift, _ = calibrated_program(
        drive.program,
        soc,
        drive.temperature_c,
        CalibrationOptions(curve=curve),
        trace.rested_voltage_v,
    )
    prior_trace = Simulator(
        SimulationSpec(experiment=adjusted, initial_soc=soc),
        temperature_k=drive.temperature_c + 273.15,
    ).solve()
    prior_v = _align(samples.time_s, adjusted.time_s, tuple(prior_trace.voltage_v + shift))
    return {
        "count": len(measured),
        "time_s": [float(v) for v in samples.time_s],
        "measured_v": measured,
        "dynamic_v": dynamic_v,
        "spme_v": spme_v,
        "prior_v": prior_v,
        "dynamic": score_voltage(
            samples, result.prediction.time_s, result.prediction.voltage_v
        ).model_dump(),
        "spme": score_voltage(
            samples, result.prediction.time_s, result.prediction.spme_v
        ).model_dump(),
        "prior": prior,
        "status": result.status,
        "used": result.prediction.used,
        "diagnostics": [item.message for item in result.diagnostics],
    }


def _figure_specs(produced: dict[str, bool], exclusion: dict[str, str]) -> tuple[FigureSpec, ...]:
    specs: list[FigureSpec] = []

    def add(
        figure_id: str,
        title: str,
        caption: str,
        x_unit: str,
        y_unit: str,
        applicability: str,
    ) -> None:
        specs.append(
            FigureSpec(
                figure_id=figure_id,
                filename=FIGURE_FILES[figure_id],
                title=title,
                caption=caption,
                x_unit=x_unit,
                y_unit=y_unit,
                applicability=applicability,
                produced=produced[figure_id],
                exclusion_reason=None if produced[figure_id] else exclusion[figure_id],
            )
        )

    add(
        "cal-voltage-overview",
        "Calibration voltage overview",
        "Measured and calibrated SPMe voltage in V versus time in h on cells 03 and 04 at 0.5 A and 2.5 A. Calibrated SPMe is the dashed blue trace.",
        "h",
        "V",
        "Full-discharge calibration window from 0.5 to 4.0 Ah withdrawn.",
    )
    add(
        "cal-residual-overview",
        "Calibration residual overview",
        "Calibrated residual in mV, defined as 1000 × (V_calibrated − V_measured), versus time in h.",
        "h",
        "mV",
        "Residuals use the recorded 0.5 to 4.0 Ah scoring samples.",
    )
    add(
        "dyn-voltage-overview",
        "Residual-start voltage overview",
        "Measured voltage, frozen residual, calibrated SPMe and nominal SPMe in V versus time in s. Calibrated SPMe is dashed and the frozen residual is dotted.",
        "s",
        "V",
        "Discharge-start window through 1200 s after the first loaded sample.",
    )
    add(
        "dyn-residual-overview",
        "Residual-start residual overview",
        "Frozen-residual and calibrated residuals in mV versus time in s.",
        "s",
        "mV",
        "Residuals are prediction minus measured voltage on the native start samples.",
    )
    for cell, step in CONDITIONS:
        load = f"{LOAD_A[step]:.1f} A"
        add(
            _figure_id("current", cell, step),
            f"Cell {cell} {load} current",
            f"Measured charging-positive current in A versus time in h for cell {cell} at {load}.",
            "h",
            "A",
            "Maccor discharge current after sign conversion. Current is charging-positive.",
        )
        add(
            _figure_id("cal-voltage", cell, step),
            f"Cell {cell} {load} calibration voltage",
            f"Measured, calibrated SPMe and nominal SPMe voltage in V versus time in h for cell {cell} at {load}. Calibrated SPMe is the dashed blue trace.",
            "h",
            "V",
            "Scoring samples lie between 0.5 and 4.0 Ah withdrawn.",
        )
        add(
            _figure_id("cal-residual", cell, step),
            f"Cell {cell} {load} calibration residual",
            f"Calibrated residual in mV versus time in h for cell {cell} at {load}. Positive residual means the calibrated voltage is higher than measured.",
            "h",
            "mV",
            "Residual is 1000 × (V_calibrated − V_measured).",
        )
        add(
            _figure_id("cal-histogram", cell, step),
            f"Cell {cell} {load} calibration residual histogram",
            f"Histogram of calibrated residuals in mV for cell {cell} at {load}. The vertical axis is sample count.",
            "mV",
            "count",
            "Every scored sample between 0.5 and 4.0 Ah is included.",
        )
        add(
            _figure_id("dyn-voltage", cell, step),
            f"Cell {cell} {load} start voltage",
            f"Measured, frozen residual, calibrated SPMe and nominal SPMe voltage in V versus time in s for cell {cell} at {load}. Calibrated SPMe is dashed and the frozen residual is dotted.",
            "s",
            "V",
            "Native samples through 1200 s after the first loaded sample.",
        )
        add(
            _figure_id("dyn-residual", cell, step),
            f"Cell {cell} {load} start residual",
            f"Frozen-residual and calibrated residuals in mV versus time in s for cell {cell} at {load}.",
            "s",
            "mV",
            "Residual is 1000 × (V_prediction − V_measured).",
        )
        add(
            _figure_id("dyn-histogram", cell, step),
            f"Cell {cell} {load} start residual histogram",
            f"Histogram of frozen-residual errors in mV for cell {cell} at {load}. The vertical axis is sample count.",
            "mV",
            "count",
            "Every native start sample is included.",
        )
    return tuple(specs)


def render_report_markdown(report: TransferReport) -> str:
    lines = [
        f"# {report.title}",
        "",
        "This report overlays measured LG M50 voltage on transfer cells 03 and 04 against "
        "the frozen cell 02 calibration and, on the discharge-start window, the frozen residual.",
        "",
        "## What ran",
        "",
    ]
    for step in report.what_ran:
        lines.append(f"{step.order}. **{step.name}.** {step.detail}")
    lines.extend(["", "## Inputs", "", DATA_CREDIT, ""])
    for key, value in report.inputs.items():
        lines.append(f"- {key}: `{value}`" if not isinstance(value, (dict, list)) else f"- {key}:")
        if isinstance(value, (dict, list)):
            lines.extend(["", "```json", json.dumps(value, indent=2, sort_keys=True), "```", ""])
    lines.extend(["", "## Method settings", "", "```json"])
    lines.append(json.dumps(report.method_settings, indent=2, sort_keys=True))
    lines.extend(["```", "", "## Diagnostics and fallbacks", ""])
    if report.diagnostics:
        lines.extend(f"- {item}" for item in report.diagnostics)
    else:
        lines.append("- No diagnostics.")
    if report.fallbacks:
        lines.extend(f"- {item}" for item in report.fallbacks)
    else:
        lines.append("- No fallback.")
    lines.extend(["", "## Results", ""])
    results = report.results
    lines.append("Calibration RMSE in mV on the 0.5–4.0 Ah samples:")
    lines.append("")
    for row in results["calibration_rows"]:
        lines.append(
            f"- Cell {row['cell']} at {row['load_a']} A: calibrated {row['calibrated']['rmse_mv']:.4f} mV, "
            f"bias {row['calibrated']['bias_mv']:.4f} mV, peak {row['calibrated']['max_absolute_mv']:.4f} mV, "
            f"{row['calibrated']['count']} samples."
        )
    lines.extend(["", "Discharge-start RMSE in mV through 1200 s:", ""])
    for row in results["dynamics_rows"]:
        lines.append(
            f"- Cell {row['cell']} at {row['load_a']} A: frozen residual {row['dynamic']['rmse_mv']:.4f} mV, "
            f"calibrated {row['prior']['rmse_mv']:.4f} mV, nominal SPMe {row['spme']['rmse_mv']:.4f} mV, "
            f"{row['dynamic']['count']} samples."
        )
    lines.extend(["", "## Figures", ""])
    for figure in report.figures:
        lines.append(f"### {figure.title}")
        lines.append("")
        if figure.produced:
            lines.append(f"![{figure.title}]({figure.filename})")
            lines.append("")
            lines.append(figure.caption)
            lines.append("")
            lines.append(f"Applicability: {figure.applicability}")
        else:
            lines.append(f"Not produced. {figure.exclusion_reason}")
        lines.append("")
    lines.extend(["## Applicability", ""])
    lines.extend(f"- {note}" for note in report.applicability)
    lines.extend(["", "## Exclusions", ""])
    lines.extend(f"- {note}" for note in report.exclusions)
    lines.extend(["", "## Provenance", "", "```json"])
    lines.append(json.dumps(report.provenance, indent=2, sort_keys=True))
    lines.extend(["```", ""])
    return "\n".join(str(line) for line in lines) + references(report.citations)


def build_transfer_report(
    data_dir: Path,
    output_dir: Path,
    *,
    download: bool = False,
    code_revision: str | None = None,
) -> TransferReport:
    """Fetch measured traces, replay frozen models, and write the figure report."""
    if output_dir.is_symlink():
        raise ValueError("report package must not use symbolic links")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    traces = _load_measured(data_dir, download)
    curve = _frozen_curve()
    revision = detect_code_revision(code_revision)
    output_dir.mkdir(parents=True, exist_ok=True)

    calibration_rows = []
    dynamics_rows = []
    trajectories: dict[str, JsonValue] = {}
    diagnostics: list[str] = []
    produced = {figure_id: False for figure_id in FIGURE_FILES}
    exclusion = {
        figure_id: "The measured trace or a required prediction was unavailable."
        for figure_id in FIGURE_FILES
    }
    cal_voltage_panels = []
    cal_residual_panels = []
    dyn_voltage_panels = []
    dyn_residual_panels = []

    for cell, step in CONDITIONS:
        trace = traces[cell][step]
        cal = _calibrate_row(trace, curve)
        dyn = _dynamics_row(trace, curve)
        load = LOAD_A[step]
        calibration_rows.append(
            {
                "cell": cell,
                "step": step,
                "load_a": load,
                "temperature_c": trace.temperature_c,
                "rested_voltage_v": trace.rested_voltage_v,
                "calibrated": cal["calibrated"],
                "nominal": cal["nominal"],
            }
        )
        dynamics_rows.append(
            {
                "cell": cell,
                "step": step,
                "load_a": load,
                "temperature_c": trace.temperature_c,
                "last_sample_s": dyn["time_s"][-1],
                "dynamic": dyn["dynamic"],
                "prior": dyn["prior"],
                "spme": dyn["spme"],
                "used": dyn["used"],
            }
        )
        diagnostics.extend(str(item) for item in cal["diagnostics"])
        diagnostics.extend(str(item) for item in dyn["diagnostics"])
        key = _condition_key(cell, step)
        trajectories[key] = {
            "current_time_s": list(trace.time_s),
            "current_a": list(trace.current_a),
            "calibration": {
                "time_s": cal["time_s"],
                "measured_v": cal["measured_v"],
                "calibrated_v": cal["calibrated_v"],
                "nominal_v": cal["nominal_v"],
            },
            "dynamics": {
                "time_s": dyn["time_s"],
                "measured_v": dyn["measured_v"],
                "dynamic_v": dyn["dynamic_v"],
                "prior_v": dyn["prior_v"],
                "spme_v": dyn["spme_v"],
            },
        }

        current_id = _figure_id("current", cell, step)
        (output_dir / FIGURE_FILES[current_id]).write_text(
            render_current(_hours(trace.time_s), trace.current_a), encoding="utf-8"
        )
        produced[current_id] = True

        cal_time_h = _hours(cal["time_s"])
        cal_voltage_series = (
            (MEASURED_COLOR, "Measured", cal["measured_v"]),
            (CALIBRATED_COLOR, "Calibrated SPMe", cal["calibrated_v"]),
            (NOMINAL_COLOR, "Nominal SPMe", cal["nominal_v"]),
        )
        cal_voltage_id = _figure_id("cal-voltage", cell, step)
        (output_dir / FIGURE_FILES[cal_voltage_id]).write_text(
            render_voltage(cal_time_h, cal_voltage_series, x_label="Time [h]", x_digits=1),
            encoding="utf-8",
        )
        produced[cal_voltage_id] = True
        cal_voltage_panels.append((_panel_label(cell, step), cal_time_h, cal_voltage_series))

        cal_residual = voltage_residuals_mv(cal["calibrated_v"], cal["measured_v"])
        cal_residual_id = _figure_id("cal-residual", cell, step)
        (output_dir / FIGURE_FILES[cal_residual_id]).write_text(
            render_residual(
                cal_time_h,
                ((CALIBRATED_COLOR, "Calibrated − measured", cal_residual),),
                x_label="Time [h]",
                x_digits=1,
            ),
            encoding="utf-8",
        )
        produced[cal_residual_id] = True
        cal_residual_panels.append(
            (
                _panel_label(cell, step),
                cal_time_h,
                ((CALIBRATED_COLOR, "Calibrated − measured", cal_residual),),
            )
        )
        cal_hist_id = _figure_id("cal-histogram", cell, step)
        (output_dir / FIGURE_FILES[cal_hist_id]).write_text(
            render_histogram(cal_residual, color=CALIBRATED_COLOR), encoding="utf-8"
        )
        produced[cal_hist_id] = True

        dyn_voltage_series = (
            (MEASURED_COLOR, "Measured", dyn["measured_v"]),
            (RESIDUAL_COLOR, "Frozen residual", dyn["dynamic_v"]),
            (PRIOR_COLOR, "Calibrated SPMe", dyn["prior_v"]),
            (NOMINAL_COLOR, "Nominal SPMe", dyn["spme_v"]),
        )
        dyn_voltage_id = _figure_id("dyn-voltage", cell, step)
        (output_dir / FIGURE_FILES[dyn_voltage_id]).write_text(
            render_voltage(dyn["time_s"], dyn_voltage_series, x_label="Time [s]", x_digits=0),
            encoding="utf-8",
        )
        produced[dyn_voltage_id] = True
        dyn_voltage_panels.append((_panel_label(cell, step), dyn["time_s"], dyn_voltage_series))

        dyn_residual = voltage_residuals_mv(dyn["dynamic_v"], dyn["measured_v"])
        prior_residual = voltage_residuals_mv(dyn["prior_v"], dyn["measured_v"])
        dyn_residual_series = (
            (RESIDUAL_COLOR, "Frozen residual", dyn_residual),
            (PRIOR_COLOR, "Calibrated SPMe", prior_residual),
        )
        dyn_residual_id = _figure_id("dyn-residual", cell, step)
        (output_dir / FIGURE_FILES[dyn_residual_id]).write_text(
            render_residual(dyn["time_s"], dyn_residual_series, x_label="Time [s]", x_digits=0),
            encoding="utf-8",
        )
        produced[dyn_residual_id] = True
        dyn_residual_panels.append((_panel_label(cell, step), dyn["time_s"], dyn_residual_series))
        dyn_hist_id = _figure_id("dyn-histogram", cell, step)
        (output_dir / FIGURE_FILES[dyn_hist_id]).write_text(
            render_histogram(dyn_residual, color=RESIDUAL_COLOR), encoding="utf-8"
        )
        produced[dyn_hist_id] = True

    overview_payloads = {
        "cal-voltage-overview": render_overview(
            cal_voltage_panels,
            x_label="Time [h]",
            y_label="Voltage [V]",
            x_digits=1,
            y_digits=2,
        ),
        "cal-residual-overview": render_overview(
            cal_residual_panels,
            x_label="Time [h]",
            y_label="Residual [mV]",
            x_digits=1,
            y_digits=1,
            zero_line=True,
        ),
        "dyn-voltage-overview": render_overview(
            dyn_voltage_panels,
            x_label="Time [s]",
            y_label="Voltage [V]",
            x_digits=0,
            y_digits=2,
        ),
        "dyn-residual-overview": render_overview(
            dyn_residual_panels,
            x_label="Time [s]",
            y_label="Residual [mV]",
            x_digits=0,
            y_digits=1,
            zero_line=True,
        ),
    }
    for figure_id, svg in overview_payloads.items():
        (output_dir / FIGURE_FILES[figure_id]).write_text(svg, encoding="utf-8")
        produced[figure_id] = True

    unique_diagnostics = tuple(dict.fromkeys(diagnostics))
    report = TransferReport(
        citations=citations("m50-calibration"),
        run_id=sha256(
            json.dumps(
                {"cells": TRANSFER_CELLS, "steps": TRANSFER_STEPS, "code_revision": revision},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16],
        title="LG M50 transfer voltage on cells 03 and 04",
        what_ran=(
            ReportStep(
                order=1,
                name="Fetch measured traces",
                detail=(
                    "Verified the Chen et al. Maccor files for cells 03 and 04 by SHA-256 "
                    "and converted discharge current to charging-positive amperes."
                ),
            ),
            ReportStep(
                order=2,
                name="Replay calibrated SPMe",
                detail=(
                    "Used the packaged cell 02 calibration curve with predict_cell on 401 "
                    "knots ending at the first sample at or above 4.01 Ah withdrawn. "
                    "Predictions were interpolated to the "
                    "native samples between 0.5 and 4.0 Ah."
                ),
            ),
            ReportStep(
                order=3,
                name="Replay frozen residual",
                detail=(
                    "Called predict_measured in dynamic mode on the native samples through "
                    "1200 s. The same window also received the prior cell 02 calibration."
                ),
            ),
            ReportStep(
                order=4,
                name="Score and plot",
                detail=(
                    f"Wrote {sum(produced.values())} figures of measured voltage against "
                    "the calibrated prediction and the frozen residual."
                ),
            ),
        ),
        inputs={
            "doi": DOI,
            "source_sha256": {cell: HASHES[cell] for cell in TRANSFER_CELLS},
            "training_cell": "02",
            "transfer_cells": list(TRANSFER_CELLS),
            "steps": list(TRANSFER_STEPS),
        },
        method_settings={
            "calibration_tool": "predict_cell",
            "residual_tool": "predict_measured",
            "calibration_knots": 401,
            "calibration_score_ah": [0.5, 4.0],
            "residual_horizon_s": 1200,
            "current_convention": "charging_positive",
            "residual_definition": "1000 * (V_prediction - V_measured)",
        },
        code_revision=revision,
        diagnostics=unique_diagnostics,
        fallbacks=(),
        results={
            "measured_voltage": True,
            "calibration_rows": calibration_rows,
            "dynamics_rows": dynamics_rows,
        },
        figures=_figure_specs(produced, exclusion),
        applicability=(
            "LG M50 constant discharge near 26.7 °C after a two-hour rest.",
            "Calibration scores use native samples between 0.5 and 4.0 Ah withdrawn.",
            "The frozen residual is recorded only on the first 1200 s of the 0.5 A and 2.5 A starts.",
            "The calibrated SPMe in both windows uses each transfer cell’s rested voltage "
            "to initialize state of charge. Nominal SPMe and the frozen residual start "
            f"at a fixed state of charge of {FULL}.",
            "Measured discharge voltages are used only for scoring and plotting.",
        ),
        exclusions=(
            "Training cell 02 is not plotted as a transfer cell.",
            "The 5.0 A and 7.5 A discharges stay outside this figure set. The residual model does not cover those rates, and the 7.5 A calibration failed the original transfer claim.",
            "FZJ windows from the residual study are not LG M50 transfer cells.",
            "Raw Maccor files are not committed.",
        ),
        provenance={
            "doi": DOI,
            "data_credit": DATA_CREDIT,
            "source_sha256": HASHES,
            "calibration_curve_cell": curve.cell_id,
            "code_revision": revision,
        },
        trajectories=trajectories,
    )
    (output_dir / "report.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(render_report_markdown(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory of verified LG M50 Maccor files")
    parser.add_argument("output_dir", type=Path, help="Empty directory for the report package")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--code-revision", help="Override the recorded code revision")
    args = parser.parse_args(argv)
    report = build_transfer_report(
        args.data_dir,
        args.output_dir,
        download=args.download,
        code_revision=args.code_revision,
    )
    verify_report_directory(args.output_dir)
    print(args.output_dir / "report.md")
    print(f"produced figures: {sum(figure.produced for figure in report.figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
