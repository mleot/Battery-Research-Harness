"""Render the saved spatial fields as a standalone, offline HTML explorer."""

import argparse
import json
from pathlib import Path

import numpy as np


def render(directory: Path, output: Path) -> None:
    with (
        np.load(directory / "test.npz", allow_pickle=False) as test,
        np.load(directory / "fitted.npz", allow_pickle=False) as fitted,
    ):
        data = dict(
            current=test["x"][:, :, 1],
            dfn=test["high_mol_m3"],
            spme=fitted["low"],
            joint=fitted["joint"],
        )
        payload = json.dumps(
            {k: v.round(3).tolist() for k, v in data.items()},
            allow_nan=False,
            separators=(",", ":"),
        )
    template = Path(__file__).with_suffix(".html").read_text()
    output.write_text(template.replace("/*DATA*/null", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.directory, args.output)
