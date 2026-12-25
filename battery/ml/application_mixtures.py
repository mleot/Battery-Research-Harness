"""Matched current distributions for the 600 s Chen2020 negative particle operator."""

import numpy as np

from battery.ml.particle import (
    SECONDS,
    application_currents,
    operator_field,
    random_currents,
    surface_nmapes,
    switching_currents,
)

REGIMES = ("smooth", "rough", "mixed")
SEEDS = (41, 42, 43)
APPLICATIONS = tuple(application_currents())


def mixed_currents(count: int, seed: int) -> np.ndarray:
    """Interleave equal numbers of smooth, isolated pulse, staircase and reversal drives."""
    if type(count) is not int or count < 4 or count % 4:
        raise ValueError("expected a positive multiple of four currents")
    n = count // 4
    rng = np.random.default_rng(seed)
    result = np.zeros((count, len(SECONDS)), dtype=np.float32)
    result[::4] = random_currents(1.0, n, seed + 1)
    # Sample distinct pulse edges even across the labeled and virtual portions.
    pair = rng.choice(150 * 360, size=n, replace=False)
    for k, index in enumerate(pair):
        pulse, steps, reversal = result[4 * k + 1 : 4 * k + 4]
        amps = rng.uniform(0.5, 2.5, 3) * rng.choice([-1, 1], 3)
        start = 2 + index // 360
        pulse[start : start + 60 + index % 360] = amps[0]
        edges = np.sort(rng.choice(np.arange(45, 556), size=4, replace=False))
        levels = np.r_[1.0, np.sort(rng.uniform(0.1, 0.9, 4))[::-1]]
        steps[1:] = amps[1] * levels[np.searchsorted(edges, SECONDS[1:], side="right")]
        turn = rng.integers(100, 501)
        reversal[1:turn] = amps[2] * rng.uniform(0.25, 1)
        reversal[turn:] = -amps[2]
    return result


def design(labels: int, virtual: int) -> tuple[dict, dict]:
    """Fixed input seeds, independent of optimizer seeds and test labels."""
    if any(type(v) is not int or v < 4 or v % 4 for v in (labels, virtual)):
        raise ValueError("labels and virtual counts must be positive multiples of four")
    n = labels + virtual
    training = {
        "smooth": random_currents(1.0, n, 7201),
        "rough": random_currents(0.1, n, 7202),
        "mixed": mixed_currents(n, 7203),
    }
    evaluation = {
        **application_currents(),
        "switching": switching_currents(24, 7205),
        "smooth": random_currents(1.0, 16, 7206),
        "rough": random_currents(0.1, 16, 7207),
    }
    check_disjoint([*training.values(), *evaluation.values()])
    return training, evaluation


def check_disjoint(groups: list[np.ndarray]) -> None:
    """Use training precision so float64 noise cannot hide a duplicate trajectory."""
    seen = set()
    for group in groups:
        if (
            group.ndim != 2
            or group.shape[1] != 601
            or np.any(group[:, 0])
            or not np.isfinite(group).all()
        ):
            raise ValueError("invalid 601-point current group")
        for current in group.astype(np.float32):
            current[current == 0] = 0  # Canonicalize signed zero.
            key = current.tobytes()
            if key in seen:
                raise ValueError("duplicate current across or within splits")
            seen.add(key)


def score(model: dict, initial: float, test: dict) -> dict:
    """Per-profile surface NMAPE in percent, without fallback or ensemble averaging."""
    errors = {}
    for name in (*APPLICATIONS, "switching", "smooth", "rough"):
        current, reference = test[name], test[name + "_surface"]
        predicted = operator_field(model, initial, current, np.array([1.0]))[0, :, 0]
        errors[name] = surface_nmapes(predicted, reference).tolist()
    groups = {k: float(np.mean(v)) for k, v in errors.items()}
    groups["application"] = float(np.mean([groups[k] for k in APPLICATIONS]))
    return dict(scores=groups, profiles=errors)


def summarize(rows: list[dict]) -> dict:
    """Within each drive set, report the median and full range over paired seeds."""
    expected = {(k, s) for k in REGIMES for s in SEEDS}
    if len(rows) != len(expected) or {(r["regime"], r["spec"]["seed"]) for r in rows} != expected:
        raise ValueError("incomplete or duplicated paired fits")
    settings = [{key: value for key, value in row["spec"].items() if key != "seed"} for row in rows]
    if any(item != settings[0] for item in settings):
        raise ValueError("unmatched fit settings")
    result = {}
    for name in REGIMES:
        values = [r["scores"] for r in rows if r["regime"] == name]
        result[name] = {}
        for key in ("application", *APPLICATIONS, "switching", "smooth", "rough"):
            x = [r[key] for r in values]
            if not np.isfinite(x).all() or min(x) < 0:
                raise ValueError("invalid score")
            result[name][key] = dict(median=float(np.median(x)), low=min(x), high=max(x))
    return result
