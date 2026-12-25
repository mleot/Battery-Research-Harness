"""Verify and render a local potential study without re-solving or re-training."""

import argparse
import json
from pathlib import Path

import numpy as np

from battery.ml import dfn_operator as dfn
from benchmarks.state_fit import digest


def inspect(root: Path) -> str:
    record = json.loads((root / "report.json").read_text())
    design = dfn.Design()
    if record["version"] != "1.0" or record["test_profiles"] != list(dfn.profiles("test")):
        raise ValueError("unexpected DFN test design")
    for name in ("train.npz", "test.npz", "weights.npz"):
        if digest(root / name) != record["artifacts"][name]:
            raise ValueError(f"changed {name}")
    with np.load(root / "weights.npz", allow_pickle=False) as archive:
        model = dfn.restore(design, dict(archive))
    with np.load(root / "test.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    current = arrays["current_a"]
    if not np.array_equal(current, np.stack(list(dfn.profiles("test").values()))):
        raise ValueError("changed test currents")
    for method, correction in model.corrections_mv(current).items():
        if not np.allclose(
            arrays["spme_mv"] + correction, arrays[method + "_mv"], rtol=0, atol=1e-5
        ):
            raise ValueError("DFN correction replay mismatch")
    profiles = []
    for i, name in enumerate(record["test_profiles"]):
        for method in ("spme", "linear", "neural"):
            errors = dfn.errors_mv(arrays[method + "_mv"][i], arrays["dfn_mv"][i])
            expected = record["paired_rmse_mv"][name][method]
            if any(not np.isclose(errors[key], expected[key], rtol=1e-6) for key in dfn.GROUPS):
                raise ValueError("inconsistent DFN report scores")
        profiles.append(
            dict(name=name, **{key: v[i].round(6).tolist() for key, v in arrays.items()})
        )
    template = Path(__file__).with_name("dfn_inspector.html").read_text()
    payload = json.dumps(profiles, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return template.replace("__DFN_PROFILES__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    (root / "index.html").write_text(inspect(root), encoding="utf-8")
