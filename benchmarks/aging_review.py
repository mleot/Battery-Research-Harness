"""Render the recorded synthetic inference pilot. Requires Pillow and rsvg-convert."""

import argparse
import json
from pathlib import Path

from benchmarks.drive_scale_figures import (
    BLACK,
    BLUE,
    GREEN,
    RED,
    _legend,
    _line,
    _save,
    _start,
    _text,
)


def inventory(root: Path, record: dict) -> None:
    run = record["transfers"][1]["solver"]["runs"][8]
    svg = _start()
    _legend(svg, 75, "Cycle-resolved SPMe", BLUE)
    _legend(svg, 303, "Accelerated anchors", RED)
    svg.append(_text(75, 54, "Lithium lost to SEI (mmol)", "start"))
    for j in range(5):
        y = 262 - 47 * j
        svg.extend([_line(71, y, 500, y, "#d9dfe5"), _text(61, y + 5, str(j * 0.5), "end")])
    for i in (1, 5, 10, 15, 20):
        svg.append(_text(75 + (i - 1) * 22, 281, str(i)))
    svg.append(_text(288, 302, "Cycle number"))
    points = [(75 + i * 22, 262 - 94000 * v) for i, v in enumerate(run["reference_loss_mol"])]
    for a, b in zip(points, points[1:], strict=False):
        svg.append(_line(*a, *b, BLUE, 2.5))
    for i, v in zip(run["cycles"], run["anchor_loss_mol"], strict=True):
        svg.append(f'<circle cx="{75 + (i - 1) * 22}" cy="{262 - 94000 * v}" r="5" fill="{RED}"/>')
    _save(root, "anchors", svg)


def transfer(root: Path, record: dict) -> None:
    svg = _start()
    _legend(svg, 86, "Direct fit", BLACK)
    _legend(svg, 210, "Bayesian", BLUE)
    _legend(svg, 340, "Neural", GREEN)
    for i in range(4):
        x = 133 + i * 110
        svg.extend([_line(x, 40, x, 250, "#d9dfe5"), _text(x, 270, f"{i * 0.02:.2f}")])
    for i, t in enumerate(record["transfers"]):
        y = 55 + i * 110
        svg.append(_text(12, y + 29, f"{t['source_a']} A → {t['target_a']} A", "start"))
        for j, (name, color) in enumerate([("direct", BLACK), ("bayes", BLUE), ("neural", GREEN)]):
            value = t["medians"][name]["abs_log_error"]
            end = 133 + 5500 * value
            svg.extend(
                [
                    _line(133, y + j * 25, end, y + j * 25, color, 14),
                    _text(end + 7, y + j * 25 + 5, f"{value:.4f}", "start"),
                ]
            )
    svg.append(_text(270, 299, "Median absolute error in ln D   ·   lower is better"))
    _save(root, "transfer", svg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    record = json.loads((root / "report.json").read_text())
    inventory(root, record)
    transfer(root, record)


if __name__ == "__main__":
    main()
