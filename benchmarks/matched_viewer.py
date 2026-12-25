"""Reopen the archived interactive study with only the Python standard library."""

import argparse
import gzip
import json
from pathlib import Path


def payload(record: dict) -> str:
    return json.dumps(record, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def write_snapshot(record: dict, path: Path) -> None:
    path.write_bytes(gzip.compress(payload(record).encode(), mtime=0))


def render(record: dict) -> str:
    template = Path(__file__).with_name("matched_inspector.html").read_text()
    if template.count("__MATCHED_JSON__") != 1:
        raise ValueError("invalid matched inspector template")
    return template.replace("__MATCHED_JSON__", payload(record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.snapshot, "rt") as source:
        html = render(json.load(source))
    with args.output.open("x") as output:
        output.write(html)
