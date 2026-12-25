"""Build an offline viewer of the two verified thermal study artifacts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence"
# Pin both documents. A regenerated study needs its own independent review of the conclusions.
DASHBOARD = "8be9704f3b2d3c7df4601d4aff161e2767836197a3a7d25b88a7980b6c91b7c9"
LEDGER = "edee9eccc6ab0fc01d20ef12847f0b9b69105951191a512fd5f3239631812108"


def _read(path: Path, expected: str) -> dict:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"unverified thermal study artifact: {path.name}")
    return json.loads(raw)


def render(directory: Path = EVIDENCE) -> str:
    """Embed only the verified traces, combined with the solver and model metadata."""
    study = _read(directory / "thermal-aging.json", LEDGER)
    data = _read(directory / "thermal-dashboard.json", DASHBOARD)
    if data["method_sha256"] != study["method_sha256"] or not data["simulated"]:
        raise ValueError("expected a matching simulated study")
    data.update(pybamm=study["pybamm"], solver=study["solver"])
    template = Path(__file__).with_name("thermal_inspector.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return template.replace("__STUDY__", encoded.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(), encoding="utf-8")
