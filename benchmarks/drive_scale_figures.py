"""Render the recorded TU Berlin drive-scale experiment, without retraining."""

import argparse
import json
import subprocess
from html import escape
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from PIL import Image

BLACK, BLUE, RED, GREEN = "#131720", "#0072B2", "#C73518", "#007850"
WIDTH, HEIGHT = 540, 310


def _start() -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}">',
        "<style>text{font:14px sans-serif;fill:#101319}</style>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]


def _text(x: float, y: float, label: str, anchor: str = "middle") -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}">{escape(label)}</text>'


def _line(x: float, y: float, x2: float, y2: float, color: str, width: float = 1.5) -> str:
    return f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"/>'


def _legend(svg: list[str], x: float, name: str, color: str) -> None:
    svg.extend([_line(x, 18, x + 20, 18, color, 2.5), _text(x + 25, 23, name, "start")])


def _save(root: Path, name: str, svg: list[str]) -> None:
    source = root / f"{name}.svg"
    png = root / f"{name}.png"
    source.write_text("\n".join([*svg, "</svg>"]) + "\n")
    subprocess.run(
        ["rsvg-convert", "-z", "3", "-o", str(png.resolve()), str(source.resolve())], check=True
    )
    with Image.open(png) as image:
        image.thumbnail((1080, 700), Image.Resampling.LANCZOS)
        image.convert("RGB").save(root / f"{name}.preview.jpg", quality=92)


def _trace(
    root: Path,
    name: str,
    label: str,
    x: list[float],
    ticks: list[float],
    series: list[tuple[str, str, list[float]]],
    *,
    training: bool = False,
) -> None:
    svg = _start()
    xmax = 350 if training else 300
    if any(not 0 <= v <= xmax for v in x) or any(b <= a for a, b in zip(x, x[1:], strict=False)):
        raise ValueError("time or update outside the plotting domain")

    def sx(v: float) -> float:
        return 78 + 444 * v / xmax

    def sy(v: float) -> float:
        return 255 - 218 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    for tick in ticks:
        pos = sy(tick)
        svg.extend([_line(73, pos, 522, pos, "#dce2e9", 1), _text(69, pos + 5, f"{tick:g}", "end")])
    for tick in range(0, xmax + 1, 50):
        svg.extend([_line(sx(tick), 255, sx(tick), 260, BLACK), _text(sx(tick), 276, str(tick))])
    svg.extend(
        [
            '<rect x="78" y="37" width="444" height="218" fill="none" stroke="black"/>',
            f'<text transform="translate(19,146) rotate(-90)" text-anchor="middle">{escape(label)}</text>',
            _text(300, 301, "Optimizer update" if training else "Time [s]"),
        ]
    )
    for j, (legend, color, values) in enumerate(series):
        if not all(isfinite(v) and ticks[0] <= v <= ticks[-1] for v in values):
            raise ValueError(f"trace outside plotted domain: {legend}")
        _legend(svg, 78 + 140 * j, legend, color)
        xy = " ".join(f"{sx(t):.2f},{sy(v):.2f}" for t, v in zip(x, values, strict=True))
        svg.append(f'<polyline points="{xy}" stroke="{color}" stroke-width="1.6" fill="none"/>')
    _save(root, name, svg)


def _comparison(root: Path, report: dict) -> None:
    svg = _start()
    _legend(svg, 140, "Seed", BLUE)
    _legend(svg, 235, "Median", BLACK)
    _legend(svg, 355, "Dynamic ridge", RED)

    def sx(v: float) -> float:
        if not 6 <= v <= 7.5:
            raise ValueError("score outside plotting domain")
        return 149 + (v - 6) / 1.5 * 365

    for i in range(6):
        tick = 6 + i * 0.3
        svg.extend(
            [_line(sx(tick), 37, sx(tick), 255, "#dce2e9"), _text(sx(tick), 275, f"{tick:.1f}")]
        )
    ref = sx(report["summary"]["controls"]["dynamic"])
    svg.extend(
        [
            _line(ref, 37, ref, 255, RED),
            '<rect x="149" y="37" width="365" height="218" fill="none" stroke="black"/>',
            _text(330, 301, "Mean profile RMSE [mV]"),
        ]
    )
    for j, (model, values) in enumerate(report["summary"]["models"].items()):
        y = 59 + 43 * j
        label = model.upper().replace("-CURRENT", " (I)")
        svg.append(_text(139, y + 5, label, "end"))
        for k, trial in enumerate(values["trials"]):
            x = sx(trial["mean_rmse_mv"])
            svg.append(f'<circle cx="{x:.2f}" cy="{y + 5 * (k - 2)}" r="3.3" fill="{BLUE}"/>')
        x = sx(values["median_mv"])
        svg.append(_line(x, y - 15, x, y + 15, BLACK, 2.5))
    _save(root, "fig01-seeds", svg)


def render(root: Path) -> None:
    """The figure selection and domains refer to the registered 25-fit study only."""
    if root.is_symlink() or (root / "report.json").is_symlink():
        raise ValueError("expected a local report directory without symbolic links")
    report = json.loads((root / "report.json").read_text())
    seeds = [17, 41, 73, 101, 137]
    names = ["mlp-32", "mlp-192", "tdnn-32", "tdnn-192", "tdnn-192-current"]
    models = report["summary"]["models"]
    if (
        report["schema"] != "drive-scale.v1"
        or report["recipe"]["updates"] != 350
        or report["recipe"]["seeds"] != seeds
        or list(models) != names
        or report["example"]["seed"] != seeds[0]
        or any([trial["seed"] for trial in m["trials"]] != seeds for m in models.values())
        or [(r["model"], r["seed"]) for r in report["training"]["trials"]]
        != [(n, s) for n in names for s in seeds]
    ):
        raise ValueError("figures require the registered 25-fit design")
    with TemporaryDirectory(dir=root) as temp:
        _plots(Path(temp), report)
        files = list(Path(temp).iterdir())
        if any((root / f.name).exists() or (root / f.name).is_symlink() for f in files):
            raise FileExistsError("choose a new directory for the figure packet")
        for file in files:
            with (root / file.name).open("xb") as output:
                output.write(file.read_bytes())


def _plots(root: Path, report: dict) -> None:
    _comparison(root, report)
    trace = report["example"]
    t = trace["time_s"]
    _trace(
        root,
        "fig02-current",
        "Current [A]",
        t,
        [-8, -6, -4, -2, 0, 2],
        [("Measured", BLACK, trace["current_a"])],
    )
    _trace(
        root,
        "fig03-electrolyte",
        "Concentration [mol/m³]",
        t,
        [750, 800, 850, 900, 950, 1000, 1050],
        [("SPMe, positive electrolyte", BLUE, trace["positive_electrolyte_mol_m3"])],
    )
    trial = next(
        q
        for q in report["training"]["trials"]
        if q["model"] == "tdnn-192" and q["seed"] == trace["seed"]
    )
    steps, losses = zip(*trial["train_rmse_mv"], strict=True)
    _trace(
        root,
        "fig04-fitting",
        "Training RMSE [mV]",
        list(steps),
        [0, 4, 8, 12, 16, 20],
        [("TDNN-192", GREEN, list(losses))],
        training=True,
    )
    _trace(
        root,
        "fig05-voltage",
        "Terminal voltage [V]",
        t,
        [3.85, 3.95, 4.05, 4.15, 4.25],
        [
            ("SPMe", BLACK, trace["spme_v"]),
            ("Measured", RED, trace["measured_v"]),
            ("TDNN-192", BLUE, trace["predicted_v"]["tdnn-192"]),
        ],
    )
    for row in report["held_out"]:
        values = [s["rmse_mv"] for s in row["scores"]["tdnn-192"].values()]
        print(row["profile"], f"{median(values):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
