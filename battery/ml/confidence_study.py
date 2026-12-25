"""Independent draws and error measurements for the transport confidence study."""

from dataclasses import dataclass

import numpy as np

from battery.ml.adaptive import PredictionSpec, Transport, estimate
from battery.ml.spme_design import reference
from battery.ml.spme_dynamics import TIMES, SaltNetwork
from battery.ml.transport_confidence import PEAK_A, SOCS, TEMPERATURES_C, Errors


@dataclass(frozen=True)
class Profile:
    current_a: np.ndarray
    initial_soc: float
    temperature_c: float
    family: str


def drives(seed: int, size: int) -> list[Profile]:
    """Independent zero-mean pulse sequences or frequency sweeps at a 5 s cadence."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(size):
        if rng.random() < 0.5:
            family = "switching"
            dwell = rng.integers(2, 17, 64)
            current = np.repeat(rng.uniform(-1, 1, len(dwell)), dwell)[: len(TIMES)]
        else:
            family = "chirp"
            phase = rng.uniform(0, 2 * np.pi)
            rate = rng.uniform(0.005, 0.04)
            acceleration = rng.uniform(0.00004, 0.0002)
            current = np.sin(phase + rate * TIMES + acceleration * TIMES**2)
        current -= current.mean()
        current *= rng.uniform(*PEAK_A) / np.max(abs(current))
        rows.append(
            Profile(
                current,
                float(rng.choice(SOCS)),
                float(rng.choice(TEMPERATURES_C)),
                family,
            )
        )
    return rows


def stress_drives(seed: int, size: int) -> list[Profile]:
    """Post-hoc shift to high-amplitude discharge-biased switching and chirps."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(size):
        if i % 2 == 0:
            family = "switching"
            current = np.repeat(rng.choice([-1.0, 1.0], len(TIMES)), rng.integers(2, 7))[
                : len(TIMES)
            ]
        else:
            family = "chirp"
            current = np.sin(rng.uniform(0, 2 * np.pi) + 0.05 * TIMES + 0.00025 * TIMES**2)
        rows.append(Profile(3 * current - 1.5, 0.55, 25.0, family))
    return rows


@dataclass(frozen=True)
class Scores:
    spread_mv: np.ndarray
    voltage_rmse_mv: np.ndarray
    salt_rmse_mol_m3: np.ndarray

    def pooled(self) -> Errors:
        return Errors(
            voltage_rmse_mv=np.sqrt(np.mean(self.voltage_rmse_mv**2)),
            salt_rmse_mol_m3=np.sqrt(np.mean(self.salt_rmse_mol_m3**2)),
        )


def compare(
    profiles: list[Profile], candidates: dict[Transport, tuple[SaltNetwork, ...]]
) -> dict[Transport, Scores]:
    """Score all 121 voltage samples and all 60 electrolyte cells per drive."""
    if not profiles:
        raise ValueError("expected a nonempty split")
    results = {mode: [] for mode in candidates}
    for profile in profiles:
        current = profile.current_a
        salt, voltage, _, _ = reference((current, profile.initial_soc, profile.temperature_c))
        for mode, members in candidates.items():
            spec = PredictionSpec(
                mode=mode,
                time_s=TIMES,
                current_a=current,
                initial_soc=profile.initial_soc,
                temperature_c=profile.temperature_c,
            )
            candidate = estimate(spec, mode, members)
            salt_delta = candidate.fields[:, 2:].reshape(len(TIMES), 60) - 1000 * salt
            results[mode].append(
                (
                    candidate.spread_mv,
                    1000 * np.sqrt(np.mean((candidate.voltage_v - voltage) ** 2)),
                    np.sqrt(np.mean(salt_delta**2)),
                )
            )
    return {mode: Scores(*np.array(values).T) for mode, values in results.items()}
