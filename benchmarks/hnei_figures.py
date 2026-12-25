"""Render the three HNEI report figures from a saved study with matplotlib and Pillow."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from PIL import Image

TEAL, BLUE, ORANGE = "#00685f", "#254fa2", "#ad3d1a"


def plot() -> Axes:
    _, ax = plt.subplots(figsize=(6.1, 4.1), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e6ea")
    return ax


def save(root: Path, ax: Axes, name: str) -> None:
    svg = root / f"{name}.svg"
    ax.figure.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    path = root / f"{name}.png"
    ax.figure.savefig(path, dpi=320)
    plt.close(ax.figure)
    with Image.open(path) as im:
        small = im.convert("RGB")
        small.thumbnail((1120, 900), Image.Resampling.LANCZOS)
        small.save(root / f"{name}.preview.jpg", quality=94, subsampling=0)


def render(root: Path) -> None:
    data = json.loads((root / "report.json").read_text())
    plt.rcParams.update(
        {
            "font.size": 13,
            "font.family": "DejaVu Sans",
            "axes.labelsize": 14,
            "legend.fontsize": 11,
            "lines.linewidth": 2,
            "svg.hashsalt": "hneiv1",
            "svg.fonttype": "none",
        }
    )
    test = data["test"]
    selected = data["selected"]
    ax = plot()
    bars = ax.barh(
        [k.capitalize() for k in test],
        [r["mean_rmse_mv"] for r in test.values()],
        height=0.6,
        color=[TEAL if k == "mean" else ORANGE if k == selected else "#607888" for k in test],
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25 * max(bars.datavalues))
    ax.set_xlabel("Mean cell voltage RMSE [mV]")
    save(root, ax, "fig01-methods")
    ax = plot()
    t = data["time_s"]
    ax.plot(t, data["observed_v"]["d"][-1], color="#161b1d", label="Cell d")
    ax.plot(t, data["predictions_v"]["mean"][-1], color=TEAL, label="Train mean")
    ax.plot(
        t, data["predictions_v"][selected][-1], color=ORANGE, ls="--", label=selected.capitalize()
    )
    ax.set(xlabel="Time since first discharge sample [s]", ylabel="Voltage [V]", xlim=(0, 1200))
    ax.legend(frameon=False)
    save(root, ax, "fig02-drive")
    ax = plot()
    ids = data["splits"]["test"]
    x = np.arange(len(ids))
    for i, (k, c) in enumerate([("mean", TEAL), ("data", BLUE), (selected, ORANGE)]):
        ax.bar(
            x + (i - 1) * 0.25,
            [test[k]["cell_rmse_mv"][j] for j in ids],
            width=0.23,
            color=c,
            label=k.capitalize(),
        )
    ax.set_xticks(x, ["Cell " + j for j in ids])
    ax.set_ylabel("Voltage RMSE [mV]")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    save(root, ax, "fig03-cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
