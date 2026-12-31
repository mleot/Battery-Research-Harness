"""Inspectable current and voltage figures for the TU Berlin drive-cycle holdouts.

Measured TU Berlin traces stay outside the package. This caller resolves the
verified cache, replays the frozen NMC063 drive calibration, checks the recorded
scores, and writes figures from the returned trajectories.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal, Self
from zipfile import ZipFile

from pydantic import Field, JsonValue, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.provenance import Citation
from battery.ml import drive_cycles
from battery.ml.drive_cycles import HORIZON_S, INITIAL_STEP_S, DriveCalibration, predict_holdout
from battery.ml.replay import score_voltage
from battery.science.voltage import voltage_residuals_mv
from battery.simulation.calibration import FULL
from battery.tools.citations import citations, references
from battery.tools.run_report import detect_code_revision
from benchmarks import drive_cycles as adapter
from benchmarks.drive_cycles import DOI, PARTS, PROFILES, URL, read, verified_range
from benchmarks.measured_inspector import EVIDENCE, verify_gate

REPORT_SCHEMA = "tu-berlin-drive-report.v1"
DEFAULT_OUTPUT = Path("examples/generated/tu-berlin-figures")
DATASET = "Lithium-Ion Battery Drive Cycle Dataset"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
CREDIT = (
    f"Jiaqi Yao, {DATASET}, Technische Universität Berlin (2024), "
    f"https://doi.org/{DOI}, CC BY 4.0 ({LICENSE_URL}). "
    "Selected 300 s windows, shifted time origins and derived model comparisons."
)
SCORE_TOLERANCE_MV = 1e-5
MEASURED_COLOR = "#000000"
SPME_COLOR = "#D55E00"
DYNAMIC_COLOR = "#0072B2"
CURRENT_COLOR = "#009E73"
HELD_OUT = tuple((cell, name) for cell in ("NMC068", "NMC069") for name in PROFILES[cell])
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
    """One executed step in the drive-cycle report path."""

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


class DriveReport(DomainModel):
    """Human- and agent-readable record of the TU Berlin drive comparison."""

    citations: tuple[Citation, ...] = ()
    schema_version: Literal["tu-berlin-drive-report.v1"] = REPORT_SCHEMA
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
        return self


def _slug(cell: str, profile: str) -> str:
    return f"{cell.lower()}-{profile.split('_', 1)[1].lower()}"


def _figure_id(kind: str, cell: str, profile: str) -> str:
    return f"{kind}-{_slug(cell, profile)}"


def _registered_figures() -> dict[str, str]:
    files: dict[str, str] = {}
    index = 1
    for cell, profile in HELD_OUT:
        for kind in ("current", "voltage", "residual"):
            figure_id = _figure_id(kind, cell, profile)
            files[figure_id] = f"fig{index:02d}-{kind}-{_slug(cell, profile)}.svg"
            index += 1
    return files


FIGURE_FILES = _registered_figures()


def _xml(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _scale(value: float, domain: tuple[float, float], pixel: tuple[float, float]) -> float:
    start, stop = domain
    if stop == start:
        return (pixel[0] + pixel[1]) / 2
    return pixel[0] + (value - start) * (pixel[1] - pixel[0]) / (stop - start)


def _domain(values: Sequence[float], pad: float = 0.08) -> tuple[float, float]:
    low, high = min(values), max(values)
    if low == high:
        delta = 0.05 if low == 0 else abs(low) * 0.05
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
        f"<desc>{_xml(CREDIT)}</desc>",
        "<style>",
        "  text { font-family: Helvetica, Arial, sans-serif; fill: #111827; }",
        "  .axis { font-size: 16px; }",
        "  .tick { font-size: 13px; fill: #111827; }",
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
    x_digits: int = 0,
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
            f'<text class="axis" transform="translate({left - 54:.2f} {(top + bottom) / 2:.2f}) '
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
        f'<polyline fill="none" stroke="{_xml(color)}" stroke-width="{width}"{dash_attr} '
        f'points="{_polyline(points)}"/>'
    )


def _series_dash(label: str) -> str | None:
    if label == "Nominal SPMe":
        return "8 4"
    if label == "Dynamic":
        return "2 3"
    return None


def _legend(
    parts: list[str],
    items: Sequence[tuple[str, str]],
    *,
    x: float,
    y: float,
) -> None:
    cursor_x = x
    for color, label in items:
        dash = _series_dash(label)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{cursor_x:.1f}" y1="{y:.1f}" x2="{cursor_x + 22:.1f}" '
            f'y2="{y:.1f}" stroke="{_xml(color)}" stroke-width="2.4"{dash_attr}/>'
        )
        parts.append(
            f'<text class="legend" x="{cursor_x + 28:.1f}" y="{y + 4:.1f}">{_xml(label)}</text>'
        )
        cursor_x += 28 + 8 * len(label) + 18


def render_current(time_s: Sequence[float], current_a: Sequence[float]) -> str:
    width, height = 540, 330
    box = (82.0, 28.0, 516.0, 256.0)
    x_domain = (time_s[0], time_s[-1])
    y_domain = _domain([*current_a, 0.0])
    parts = _svg_open(width, height, "Measured charging-positive current")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Time [s]",
        y_label="Current [A]",
        y_digits=2,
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


def render_voltage(
    time_s: Sequence[float],
    series: Sequence[tuple[str, str, Sequence[float]]],
) -> str:
    width, height = 540, 376
    box = (82.0, 20.0, 516.0, 248.0)
    values = [value for _, _, ys in series for value in ys]
    x_domain = (time_s[0], time_s[-1])
    y_domain = _domain(values)
    parts = _svg_open(width, height, "Measured and predicted terminal voltage")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Time [s]",
        y_label="Voltage [V]",
        y_digits=3,
    )
    rank = {"Measured": 0, "Nominal SPMe": 1, "Dynamic": 2}
    for color, label, ys in sorted(series, key=lambda item: rank.get(item[1], 1)):
        _line_series(
            parts,
            time_s,
            ys,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            color=color,
            width=2.6 if label == "Dynamic" else 2.2,
            dash=_series_dash(label),
        )
    _legend(parts, [(color, label) for color, label, _ in series], x=82.0, y=348.0)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_residual(
    time_s: Sequence[float],
    series: Sequence[tuple[str, str, Sequence[float]]],
) -> str:
    width, height = 540, 360
    box = (82.0, 20.0, 516.0, 248.0)
    values = [0.0, *[value for _, _, ys in series for value in ys]]
    x_domain = (time_s[0], time_s[-1])
    y_domain = _domain(values)
    parts = _svg_open(width, height, "Voltage residual against measured voltage")
    _axes(
        parts,
        box=box,
        x_domain=x_domain,
        y_domain=y_domain,
        x_label="Time [s]",
        y_label="Residual [mV]",
        y_digits=1,
    )
    zero_y = _scale(0.0, y_domain, (box[3], box[1]))
    parts.append(
        f'<line x1="{box[0]}" y1="{zero_y:.2f}" x2="{box[2]}" y2="{zero_y:.2f}" '
        'stroke="#6b7280" stroke-dasharray="4 4"/>'
    )
    for color, label, ys in series:
        _line_series(
            parts,
            time_s,
            ys,
            box=box,
            x_domain=x_domain,
            y_domain=y_domain,
            color=color,
            width=2.4,
            dash=_series_dash(label),
        )
    _legend(parts, [(color, label) for color, label, _ in series], x=82.0, y=334.0)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def require_produced_figures(report: DriveReport, claimed: Sequence[str]) -> None:
    produced = {figure.figure_id for figure in report.figures if figure.produced}
    missing = [figure_id for figure_id in claimed if figure_id not in produced]
    if missing:
        raise MissingFigureError(f"unproduced figures: {', '.join(missing)}")


def load_report(path: Path) -> DriveReport:
    return DriveReport.model_validate_json(path.read_text())


def verify_report_directory(directory: Path) -> DriveReport:
    report = load_report(directory / "report.json")
    for figure in report.figures:
        path = directory / figure.filename
        if figure.produced and not path.is_file():
            raise FileNotFoundError(path)
        if not figure.produced and path.exists():
            raise ValueError(f"excluded figure was written: {figure.filename}")
    return report


def _open_archive(cache: Path, download: bool) -> TemporaryFile:
    handle = TemporaryFile()
    try:
        for part in PARTS:
            handle.seek(part[1])
            handle.write(verified_range(cache, part, download))
    except Exception:
        handle.close()
        raise
    return handle


def _display_name(profile: str) -> str:
    return profile.split("_", 1)[1]


def _result_label(row: dict[str, JsonValue]) -> str:
    if row["passes"]:
        return "Pass"
    if row["above_training_peak"]:
        return "Above peak"
    if row["dynamic"]["rmse_mv"] > row["spme"]["rmse_mv"]:
        return "Worse than SPMe"
    return "Missed 10% improvement"


def _round_score(value: float) -> float:
    return round(value, 4)


def _figure_specs() -> tuple[FigureSpec, ...]:
    figures: list[FigureSpec] = []
    index = 1
    for cell, profile in HELD_OUT:
        name = _display_name(profile)
        figures.append(
            FigureSpec(
                figure_id=_figure_id("current", cell, profile),
                filename=FIGURE_FILES[_figure_id("current", cell, profile)],
                title=f"{cell} {name} current",
                caption=(
                    f"Figure {index}. Measured charging-positive current in A versus time in s "
                    f"for {cell} {name}."
                ),
                x_unit="s",
                y_unit="A",
                applicability="Held-out 300 s idle and discharge window at native timestamps.",
                produced=True,
            )
        )
        index += 1
        figures.append(
            FigureSpec(
                figure_id=_figure_id("voltage", cell, profile),
                filename=FIGURE_FILES[_figure_id("voltage", cell, profile)],
                title=f"{cell} {name} voltage",
                caption=(
                    f"Figure {index}. Measured, nominal SPMe and dynamic voltage in V versus "
                    f"time in s for {cell} {name}. Nominal SPMe is dashed and the dynamic "
                    "correction is dotted."
                ),
                x_unit="s",
                y_unit="V",
                applicability=(
                    "Held-out voltage is used only to score and plot. Prediction uses current "
                    "and the frozen NMC063 coefficients."
                ),
                produced=True,
            )
        )
        index += 1
        figures.append(
            FigureSpec(
                figure_id=_figure_id("residual", cell, profile),
                filename=FIGURE_FILES[_figure_id("residual", cell, profile)],
                title=f"{cell} {name} residual",
                caption=(
                    f"Figure {index}. Voltage residual in mV, defined as "
                    "1000 × (V_prediction − V_measured), versus time in s for "
                    f"{cell} {name}. Nominal SPMe is dashed and the dynamic correction is dotted."
                ),
                x_unit="s",
                y_unit="mV",
                applicability="Positive residual means the prediction sits above the measurement.",
                produced=True,
            )
        )
        index += 1
    return tuple(figures)


def render_report_markdown(report: DriveReport) -> str:
    lines = [
        f"# {report.title}",
        "",
        "This report overlays measured LG M50LT voltage on the eight held-out TU Berlin",
        "drives against nominal Chen2020 SPMe and the frozen NMC063 dynamic correction.",
        "",
        f"Measurements from Jiaqi Yao, [{DATASET}](https://doi.org/{DOI}), "
        f"Technische Universität Berlin (2024), [CC BY 4.0]({LICENSE_URL}). "
        "We selected 300 s segments, shifted their time origins and added model comparisons.",
        "",
        "## What ran",
        "",
    ]
    for step in report.what_ran:
        lines.append(f"{step.order}. **{step.name}.** {step.detail}")
    lines.extend(["", "## Inputs", ""])
    for key, value in report.inputs.items():
        if key == "attribution":
            continue
        if isinstance(value, (dict, list)):
            lines.append(f"- {key}:")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(value, indent=2))
            lines.append("```")
            lines.append("")
        else:
            lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Method settings", "", "```json"])
    lines.append(json.dumps(report.method_settings, indent=2))
    lines.extend(["```", "", "## Diagnostics and fallbacks", ""])
    if report.diagnostics:
        lines.extend(f"- {item}" for item in report.diagnostics)
    else:
        lines.append("- No diagnostics.")
    if report.fallbacks:
        lines.extend(f"- {item}" for item in report.fallbacks)
    else:
        lines.append("- No fallback. Every held-out simulation completed on the requested path.")
    lines.extend(["", "## Results", ""])
    held_out = report.results["held_out"]
    if not isinstance(held_out, list):
        raise TypeError("held_out results must be a list")
    lines.append(
        "Each drive has 3,300 native samples. A pass requires at least 10% lower RMSE "
        "than both nominal SPMe and the static fit, with peak current within the training range."
    )
    lines.append("")
    for row in held_out:
        if not isinstance(row, dict):
            raise TypeError("held-out row must be an object")
        lines.append(
            f"- {row['cell']} {_display_name(str(row['profile']))}: "
            f"RMSE for SPMe {row['spme_rmse_mv']} mV, static {row['static_rmse_mv']} mV, "
            f"dynamic {row['dynamic_rmse_mv']} mV, "
            f"dynamic bias {row['dynamic_bias_mv']} mV, peak {row['dynamic_peak_mv']} mV, "
            f"{row['result']}."
        )
    lines.append("")
    lines.append(
        f"All-profile gate: {'passed' if report.results['passes_all_profiles'] else 'missed'}."
    )
    lines.extend(["", "## Figures", ""])
    for figure in report.figures:
        lines.extend(
            [
                f"### {figure.title}",
                "",
                f"![{figure.title}]({figure.filename})",
                "",
                figure.caption,
                "",
                f"Applicability: {figure.applicability}",
                "",
            ]
        )
    lines.extend(["## Applicability", ""])
    lines.extend(f"- {item}" for item in report.applicability)
    lines.extend(["", "## Exclusions", ""])
    lines.extend(f"- {item}" for item in report.exclusions)
    lines.extend(["", "## Provenance", "", "```json"])
    lines.append(json.dumps(report.provenance, indent=2))
    lines.extend(["```", ""])
    return "\n".join(lines) + references(report.citations)


def build_drive_report(
    cache: Path,
    *,
    download: bool = False,
    code_revision: str | None = None,
    evidence: Path = EVIDENCE,
) -> tuple[DriveReport, dict[str, str]]:
    study = json.loads(evidence.read_text())
    curve = DriveCalibration.model_validate(study["fitted"])
    records = study["held_out"]
    if [(row["cell"], row["profile"]) for row in records] != list(HELD_OUT):
        raise ValueError("changed holdout selection")
    if study["passes_all_profiles"] is not all(row["passes"] for row in records):
        raise ValueError("stale aggregate decision")
    if (
        curve.cell != "NMC063"
        or curve.profiles != PROFILES["NMC063"]
        or study["initial_soc"] != FULL
        or study["initial_step_s"] != INITIAL_STEP_S
        or study["horizon_s"] != HORIZON_S
        or study["ambient_c"] != 25
        or study["parameter_set"] != "Chen2020"
        or study["dataset"]["doi"] != DOI
        or study["method_sha256"]
        != sha256(
            Path(drive_cycles.__file__).read_bytes() + Path(adapter.__file__).read_bytes()
        ).hexdigest()
    ):
        raise ValueError("stale drive method or inputs")
    figures_svg: dict[str, str] = {}
    trajectories: dict[str, JsonValue] = {}
    result_rows: list[dict[str, JsonValue]] = []
    diagnostics: list[str] = []
    with _open_archive(cache, download) as handle, ZipFile(handle) as archive:
        for record in records:
            case, start_s = read(archive, record["cell"], record["profile"])
            if case.drive.source_sha256 != record["source_sha256"]:
                raise ValueError("changed measured source")
            prediction = predict_holdout(curve, case.drive, allow_peak_extrapolation=True)
            scores = {
                key: score_voltage(
                    case.observed, prediction.time_s, getattr(prediction, key + "_v")
                )
                for key in ("spme", "static", "dynamic", "bias_only")
            }
            for key, score in scores.items():
                recorded = record[key]
                if (
                    any(
                        not isfinite(recorded[field])
                        or abs(recorded[field] - value) > SCORE_TOLERANCE_MV
                        for field, value in score.model_dump().items()
                        if field != "count"
                    )
                    or recorded["count"] != score.count
                    or score.count != 3300
                ):
                    raise ValueError("holdout replay disagrees with frozen evidence")
            verify_gate(
                record,
                -min(case.drive.program.current_a),
                bool(prediction.above_training_peak),
                start_s,
            )
            time_s = list(prediction.time_s)
            current_a = list(case.drive.program.current_a)
            measured = list(case.observed.voltage_v)
            spme = list(prediction.spme_v)
            dynamic = list(prediction.dynamic_v)
            spme_residual = voltage_residuals_mv(spme, measured)
            dynamic_residual = voltage_residuals_mv(dynamic, measured)
            cell, profile = record["cell"], record["profile"]
            figures_svg[FIGURE_FILES[_figure_id("current", cell, profile)]] = render_current(
                time_s, current_a
            )
            figures_svg[FIGURE_FILES[_figure_id("voltage", cell, profile)]] = render_voltage(
                time_s,
                (
                    (MEASURED_COLOR, "Measured", measured),
                    (SPME_COLOR, "Nominal SPMe", spme),
                    (DYNAMIC_COLOR, "Dynamic", dynamic),
                ),
            )
            figures_svg[FIGURE_FILES[_figure_id("residual", cell, profile)]] = render_residual(
                time_s,
                (
                    (SPME_COLOR, "Nominal SPMe", spme_residual),
                    (DYNAMIC_COLOR, "Dynamic", dynamic_residual),
                ),
            )
            key = _slug(cell, profile)
            trajectories[key] = {
                "time_s": time_s,
                "current_a": current_a,
                "measured_v": measured,
                "spme_v": spme,
                "dynamic_v": dynamic,
            }
            result_rows.append(
                {
                    "cell": cell,
                    "profile": profile,
                    "peak_a": record["peak_a"],
                    "start_s": record["start_s"],
                    "count": record["dynamic"]["count"],
                    "spme_rmse_mv": _round_score(record["spme"]["rmse_mv"]),
                    "spme_bias_mv": _round_score(record["spme"]["bias_mv"]),
                    "dynamic_rmse_mv": _round_score(record["dynamic"]["rmse_mv"]),
                    "dynamic_bias_mv": _round_score(record["dynamic"]["bias_mv"]),
                    "dynamic_peak_mv": _round_score(record["dynamic"]["max_absolute_mv"]),
                    "static_rmse_mv": _round_score(record["static"]["rmse_mv"]),
                    "improves_by_10pct": record["improves_by_10pct"],
                    "above_training_peak": record["above_training_peak"],
                    "passes": record["passes"],
                    "result": _result_label(record),
                    "source_sha256": record["source_sha256"],
                }
            )
            if prediction.above_training_peak:
                diagnostics.append(
                    f"{cell} {_display_name(profile)} peak current exceeds the training "
                    f"maximum of {curve.peak_a:.4f} A. The plot uses the recorded diagnostic "
                    "path that ordinary holdout prediction refuses."
                )
    revision = detect_code_revision(code_revision)
    report = DriveReport(
        citations=citations("drives"),
        run_id=sha256(f"{revision}:{study['method_sha256']}".encode()).hexdigest()[:32],
        title="TU Berlin LG M50LT held-out drive voltage",
        what_ran=(
            ReportStep(
                order=1,
                name="Fetch measured traces",
                detail=(
                    "Verified the TU Berlin 25 °C split archive ranges by SHA-256 and opened "
                    "only the named CSV members."
                ),
            ),
            ReportStep(
                order=2,
                name="Replay frozen calibration",
                detail=(
                    "Loaded the recorded NMC063 coefficients and called predict_holdout on "
                    "each unseen cell and profile. Measured voltage was not a forecast input."
                ),
            ),
            ReportStep(
                order=3,
                name="Score and plot",
                detail=(
                    "Checked the replayed RMSE, bias and peak residual against "
                    "docs/evidence/drive-cycles.json, then wrote current, voltage and residual "
                    "figures for every held-out drive."
                ),
            ),
        ),
        inputs={
            "doi": DOI,
            "url": URL,
            "license": "CC BY 4.0",
            "attribution": CREDIT,
            "training_cell": "NMC063",
            "held_out_cells": ["NMC068", "NMC069"],
            "source_sha256": {
                f"{row['cell']}:{row['profile']}": row["source_sha256"] for row in records
            },
        },
        method_settings={
            "parameter_set": "Chen2020",
            "initial_soc": study["initial_soc"],
            "ambient_c": 25,
            "horizon_s": 300,
            "current_convention": "charging_positive",
            "residual_definition": "1000 * (V_prediction - V_measured)",
            "allow_peak_extrapolation": True,
            "fitted_method_version": curve.method_version,
        },
        code_revision=revision,
        diagnostics=tuple(diagnostics),
        fallbacks=(),
        results={
            "held_out": result_rows,
            "passes_all_profiles": study["passes_all_profiles"],
            "pass_count": sum(1 for row in records if row["passes"]),
        },
        figures=_figure_specs(),
        applicability=(
            "The chemistry is LG M50LT at 25 °C on 300 s idle and discharge windows.",
            "The learned correction was fit on NMC063 and frozen before the holdout cells.",
            "HWFET and US06 are plotted as recorded diagnostics above the training peak current.",
        ),
        exclusions=(
            "Training drives on NMC063 are not plotted.",
            "Offset-only and static fits are omitted from the overlays.",
            "The JSON includes measured time, current and voltage excerpts. Full CSVs are omitted.",
            "The generated mobile reader is not committed.",
        ),
        provenance={
            "evidence": "docs/evidence/drive-cycles.json",
            "method_sha256": study["method_sha256"],
            "code_revision": revision,
            "dataset_doi": DOI,
        },
        trajectories=trajectories,
    )
    return report, figures_svg


def write_report(directory: Path, report: DriveReport, figures: dict[str, str]) -> None:
    # Never replace a committed snapshot or follow a pre-existing output symlink.
    directory.mkdir(parents=True, exist_ok=False)
    for figure in report.figures:
        if figure.produced:
            (directory / figure.filename).write_text(figures[figure.filename], encoding="utf-8")
    (directory / "report.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (directory / "report.md").write_text(render_report_markdown(report), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "output", type=Path, nargs="?", default=DEFAULT_OUTPUT, help="new output directory"
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--code-revision")
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error("choose an unused output directory")
    report, figures = build_drive_report(
        args.cache, download=args.download, code_revision=args.code_revision
    )
    write_report(args.output, report, figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
