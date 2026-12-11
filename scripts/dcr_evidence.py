"""Generate reproducible numerical and SVG visual evidence for DCR v1."""

from math import expm1
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository
from battery.science.resistance import DCREstimate, DCRSpec, DCRUnavailable, calculate_dcr
from examples.synthetic_cycling import (
    _OCV_V,
    _R0_OHM,
    _R1_OHM,
    _TAU_S,
    PULSE_START,
    PULSE_STOP,
    write_synthetic_dataset,
)

OUTPUT_SVG = Path(__file__).resolve().parents[1] / "docs" / "evidence" / "dcr-v1-evidence.svg"


def _analytic_r(elapsed_s: float) -> float:
    return _R0_OHM - _R1_OHM * expm1(-elapsed_s / _TAU_S)


def _scale(value: float, domain: tuple[float, float], pixel_range: tuple[float, float]) -> float:
    d0, d1 = domain
    p0, p1 = pixel_range
    return p0 + (value - d0) / (d1 - d0) * (p1 - p0)


def _polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def render_evidence_svg(
    trace: pl.DataFrame,
    discharge_estimates: tuple[DCREstimate, ...],
    charge_estimates: tuple[DCREstimate, ...],
) -> str:
    """Render a two-panel SVG verifying the synthetic pulse trace and analytic R(t) fit."""
    width, height = 940, 410

    # Panel 1: Voltage trace [3.5, 16.5] s -> x in [68, 445], V in [3.67, 3.76] -> y in [330, 72]
    p1_x = (68.0, 445.0)
    p1_y = (330.0, 72.0)
    t_dom = (3.5, 16.5)
    v_dom = (3.67, 3.76)

    windowed = trace.filter(
        (pl.col("test_time_second") >= t_dom[0]) & (pl.col("test_time_second") <= t_dom[1])
    )
    v_points = [
        (_scale(t, t_dom, p1_x), _scale(v, v_dom, p1_y))
        for t, v in zip(
            windowed.get_column("test_time_second").to_list(),
            windowed.get_column("voltage_volt").to_list(),
            strict=True,
        )
    ]

    base_x0 = _scale(4.0, t_dom, p1_x)
    base_x1 = _scale(5.0, t_dom, p1_x)
    onset_x = _scale(5.0, t_dom, p1_x)
    trunc_x = _scale(13.0, t_dom, p1_x)

    # Panel 2: Analytic R(t) vs Observed [0, 11.5] s -> x in [525, 905], R in [0, 50] mOhm
    p2_x = (525.0, 905.0)
    p2_y = (330.0, 72.0)
    e_dom = (0.0, 11.5)
    r_dom = (0.0, 50.0)

    analytic_points = [
        (
            _scale(step * 0.1, e_dom, p2_x),
            _scale(_analytic_r(step * 0.1) * 1000.0, r_dom, p2_y),
        )
        for step in range(116)
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="DCR v1 synthetic pulse verification plots">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, "
        "sans-serif; fill: #1f2937; }",
        "  .title { font-size: 15px; font-weight: 600; }",
        "  .panel-title { font-size: 13px; font-weight: 600; }",
        "  .axis-label { font-size: 11px; fill: #4b5563; }",
        "  .tick { font-size: 10px; fill: #6b7280; }",
        "  .annot { font-size: 10px; font-weight: 500; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; }",
        "  .axis { stroke: #9ca3af; stroke-width: 1.2; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        '<text x="24" y="30" class="title">'
        "DCR v1 Evidence — Synthetic Single-RC Pulse (R0 = 12 mΩ, R1 = 34 mΩ, τ = 3.0 s, ±1.5 A)"
        "</text>",
        # Panel 1 header and frame
        '<text x="68" y="58" class="panel-title">1. Discharge Pulse Trace &amp; Evaluation Windows</text>',
        f'<rect x="{base_x0:.2f}" y="{p1_y[1]:.2f}" width="{base_x1 - base_x0:.2f}" '
        f'height="{p1_y[0] - p1_y[1]:.2f}" fill="#dcfce7" opacity="0.85"/>',
    ]

    # Panel 1 gridlines and ticks
    for v_tick in (3.68, 3.70, 3.72, 3.74, 3.76):
        y = _scale(v_tick, v_dom, p1_y)
        parts.append(
            f'<line x1="{p1_x[0]:.1f}" y1="{y:.2f}" x2="{p1_x[1]:.1f}" y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{p1_x[0] - 8:.1f}" y="{y + 3:.2f}" text-anchor="end" class="tick">'
            f"{v_tick:.2f}</text>"
        )
    for t_tick in (4, 6, 8, 10, 12, 14, 16):
        x = _scale(float(t_tick), t_dom, p1_x)
        parts.append(
            f'<line x1="{x:.2f}" y1="{p1_y[1]:.1f}" x2="{x:.2f}" y2="{p1_y[0]:.1f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{p1_y[0] + 16:.1f}" text-anchor="middle" class="tick">'
            f"{t_tick}</text>"
        )

    parts.extend(
        [
            f'<line x1="{p1_x[0]}" y1="{p1_y[0]}" x2="{p1_x[1]}" y2="{p1_y[0]}" class="axis"/>',
            f'<line x1="{p1_x[0]}" y1="{p1_y[1]}" x2="{p1_x[0]}" y2="{p1_y[0]}" class="axis"/>',
            f'<line x1="{onset_x:.2f}" y1="{p1_y[1]}" x2="{onset_x:.2f}" y2="{p1_y[0]}" '
            'stroke="#16a34a" stroke-width="1.3" stroke-dasharray="4,3"/>',
            f'<line x1="{trunc_x:.2f}" y1="{p1_y[1]}" x2="{trunc_x:.2f}" y2="{p1_y[0]}" '
            'stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,3"/>',
            f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2" points="{_polyline(v_points)}"/>',
            f'<text x="{(base_x0 + base_x1) / 2:.2f}" y="{p1_y[1] + 15:.1f}" '
            'text-anchor="middle" class="annot" fill="#15803d">Baseline</text>',
            f'<text x="{onset_x + 4:.2f}" y="{p1_y[0] - 8:.1f}" class="annot" fill="#15803d">'
            "t0 = 5.0 s</text>",
            f'<text x="{trunc_x - 4:.2f}" y="{p1_y[1] + 15:.1f}" text-anchor="end" '
            'class="annot" fill="#dc2626">8 s cutoff</text>',
            f'<text x="{(p1_x[0] + p1_x[1]) / 2:.1f}" y="{p1_y[0] + 34:.1f}" '
            'text-anchor="middle" class="axis-label">Test time (s)</text>',
            f'<text x="20" y="{(p1_y[0] + p1_y[1]) / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 20 {(p1_y[0] + p1_y[1]) / 2:.1f})" class="axis-label">'
            "Voltage (V)</text>",
        ]
    )

    # Panel 1 evaluation markers
    for est in discharge_estimates:
        target_t = 5.0 + est.measurement_time_s
        target_v = _OCV_V + est.delta_voltage_v
        cx = _scale(target_t, t_dom, p1_x)
        cy = _scale(target_v, v_dom, p1_y)
        parts.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4" fill="#ea580c" stroke="#ffffff" '
            'stroke-width="1.2"/>'
        )
        dx, dy = (6.0, -8.0) if est.measurement_time_s != 0.1 else (6.0, 12.0)
        parts.append(
            f'<text x="{cx + dx:.2f}" y="{cy + dy:.2f}" class="annot" fill="#9a3412">'
            f"+{est.measurement_time_s:g} s</text>"
        )

    # Panel 2 header, gridlines, and ticks
    parts.append(
        '<text x="525" y="58" class="panel-title">2. Analytic R(t) vs. calculate_dcr Estimates</text>'
    )
    for r_tick in (0, 10, 20, 30, 40, 50):
        y = _scale(float(r_tick), r_dom, p2_y)
        parts.append(
            f'<line x1="{p2_x[0]:.1f}" y1="{y:.2f}" x2="{p2_x[1]:.1f}" y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{p2_x[0] - 8:.1f}" y="{y + 3:.2f}" text-anchor="end" class="tick">'
            f"{r_tick}</text>"
        )
    for e_tick in (0, 2, 4, 6, 8, 10):
        x = _scale(float(e_tick), e_dom, p2_x)
        parts.append(
            f'<line x1="{x:.2f}" y1="{p2_y[1]:.1f}" x2="{x:.2f}" y2="{p2_y[0]:.1f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{p2_y[0] + 16:.1f}" text-anchor="middle" class="tick">'
            f"{e_tick}</text>"
        )

    parts.extend(
        [
            f'<line x1="{p2_x[0]}" y1="{p2_y[0]}" x2="{p2_x[1]}" y2="{p2_y[0]}" class="axis"/>',
            f'<line x1="{p2_x[0]}" y1="{p2_y[1]}" x2="{p2_x[0]}" y2="{p2_y[0]}" class="axis"/>',
            f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2" '
            f'points="{_polyline(analytic_points)}"/>',
            f'<text x="{(p2_x[0] + p2_x[1]) / 2:.1f}" y="{p2_y[0] + 34:.1f}" '
            'text-anchor="middle" class="axis-label">Elapsed time after onset (s)</text>',
            f'<text x="485" y="{(p2_y[0] + p2_y[1]) / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 485 {(p2_y[0] + p2_y[1]) / 2:.1f})" class="axis-label">'
            "DC Resistance (mΩ)</text>",
        ]
    )

    # Panel 2 observed discharge & symmetric charge points
    for d_est, c_est in zip(discharge_estimates, charge_estimates, strict=True):
        cx = _scale(d_est.measurement_time_s, e_dom, p2_x)
        cy = _scale(d_est.resistance_ohm * 1000.0, r_dom, p2_y)
        cy_c = _scale(c_est.resistance_ohm * 1000.0, r_dom, p2_y)
        parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.5" fill="#ea580c"/>')
        parts.append(
            f'<circle cx="{cx:.2f}" cy="{cy_c:.2f}" r="7" fill="none" stroke="#16a34a" '
            'stroke-width="1.6"/>'
        )
        label_x = cx + 10.0 if d_est.measurement_time_s < 5.0 else cx - 10.0
        anchor = "start" if d_est.measurement_time_s < 5.0 else "end"
        label_y = cy + 14.0 if d_est.measurement_time_s == 0.1 else cy - 10.0
        parts.append(
            f'<text x="{label_x:.2f}" y="{label_y:.2f}" text-anchor="{anchor}" '
            f'class="annot" fill="#1f2937">{d_est.resistance_ohm * 1000.0:.2f} mΩ</text>'
        )

    # Legend at bottom
    parts.extend(
        [
            '<line x1="68" y1="392" x2="90" y2="392" stroke="#1d4ed8" stroke-width="2"/>',
            '<text x="96" y="396" class="tick">Analytic / synthetic trace</text>',
            '<circle cx="242" cy="392" r="4.5" fill="#ea580c"/>',
            '<text x="252" y="396" class="tick">Observed discharge (-1.5 A)</text>',
            '<circle cx="408" cy="392" r="6" fill="none" stroke="#16a34a" stroke-width="1.6"/>',
            '<text x="420" y="396" class="tick">Observed charge (+1.5 A, identical R)</text>',
            '<rect x="630" y="386" width="14" height="10" fill="#dcfce7" stroke="#16a34a" '
            'stroke-width="0.8"/>',
            '<text x="650" y="396" class="tick">Required 1.0 s baseline window [4.0, 5.0) s</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def main() -> int:
    with TemporaryDirectory() as directory:
        fixture_dir = Path(directory) / "fixture"
        dataset = write_synthetic_dataset(fixture_dir)
        repo = LocalParquetRepository(fixture_dir)
        full_frame = repo.scan(dataset).collect()

    baseline = full_frame.slice(0, PULSE_START)
    pulse = full_frame.slice(PULSE_START, PULSE_STOP - PULSE_START)
    spec = DCRSpec()

    discharge = calculate_dcr(pulse, baseline_samples=baseline, spec=spec)
    charge_pulse = pulse.with_columns(
        (2.0 * _OCV_V - pl.col("voltage_volt")).alias("voltage_volt"),
        (-pl.col("current_ampere")).alias("current_ampere"),
    )
    charge = calculate_dcr(charge_pulse, baseline_samples=baseline, spec=spec)

    discharge_estimates = tuple(item for item in discharge if isinstance(item, DCREstimate))
    charge_estimates = tuple(item for item in charge if isinstance(item, DCREstimate))

    OUTPUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_SVG.write_text(
        render_evidence_svg(full_frame, discharge_estimates, charge_estimates),
        encoding="utf-8",
    )

    # Boundary checks for the Markdown evidence table
    truncated = calculate_dcr(pulse.slice(0, 81), baseline_samples=baseline, spec=spec)[2]
    gapped_pulse = pulse.filter(
        (pl.col("test_time_second") <= 14.7001) | (pl.col("test_time_second") >= 15.2999)
    )
    gapped = calculate_dcr(
        gapped_pulse,
        baseline_samples=baseline,
        spec=DCRSpec(measurement_times_s=(10.0,), maximum_interpolation_gap_s=0.2),
    )[0]
    short_base = baseline.filter(pl.col("test_time_second") >= 4.5999)
    short_baseline = calculate_dcr(
        pulse, baseline_samples=short_base, spec=DCRSpec(measurement_times_s=(10.0,))
    )[0]

    print(f"Wrote {OUTPUT_SVG}")
    print()
    print("| Case | Time (s) | Expected | Observed | Error / Diagnostic |")
    print("| --- | ---: | --- | --- | --- |")
    for est in discharge_estimates:
        expected = _analytic_r(est.measurement_time_s)
        err = abs(est.resistance_ohm - expected)
        print(
            f"| Synthetic RC discharge (`-1.5 A`) | {est.measurement_time_s:g} | "
            f"`{expected:.6f} Ω` | `{est.resistance_ohm:.6f} Ω` | `{err:.2e} Ω` (`valid`) |"
        )
    charge_10 = charge_estimates[2]
    print(
        f"| Synthetic RC charge (`+1.5 A`) | 10 | "
        f"`{_analytic_r(10.0):.6f} Ω` | `{charge_10.resistance_ohm:.6f} Ω` | "
        f"`{abs(charge_10.resistance_ohm - _analytic_r(10.0)):.2e} Ω` (`valid`) |"
    )
    for label, outcome in (
        ("Truncated pulse (ends at 8.0 s)", truncated),
        ("Sampling gap (0.6 s > 0.2 s limit)", gapped),
        ("Incomplete baseline (`[4.6, 5.0)` s)", short_baseline),
    ):
        assert isinstance(outcome, DCRUnavailable)
        code = outcome.diagnostics[0].code
        print(f"| {label} | 10 | `DCRUnavailable` | `DCRUnavailable` | `{code}` |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
