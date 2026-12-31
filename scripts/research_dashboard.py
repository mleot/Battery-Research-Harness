"""Build a standalone research view from the catalog and archived summaries."""

import argparse
import json
from pathlib import Path

from battery.tools.research import catalog
from scripts.research_index import validate


def render() -> str:
    data = catalog()
    validate(data)
    scores = {}
    for key, slug in (("pilot", "application-mixtures"), ("large", "application-large-1225")):
        path = Path("docs/evidence") / slug / "report.json"
        scores[key] = json.loads(path.read_text())["summary"]
    linked = {Path(p).parts[2] for m in data.methods for p in m.evidence}
    gaps = sorted(
        p.name
        for p in Path("docs/evidence").iterdir()
        if p.name not in linked and not p.name.startswith(".")
    )
    packets = sorted(p.parent.name for p in Path("docs/evidence").glob("*/README.md"))
    payload = json.dumps(
        dict(**data.model_dump(mode="json"), packets=packets, scores=scores, gaps=gaps),
        allow_nan=False,
    ).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("__DATA__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render())
