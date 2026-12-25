"""Causal nonlinear correction to the linearized SPMe electrolyte field."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from battery.simulation.spme_operator import Cell, linear_states

DT = 5
TIMES = np.arange(0, 601, DT)


def history(z: np.ndarray) -> np.ndarray:
    """Current-driven linear salt deviations plus memories of quadratic and cubic terms."""
    return advance_history(z)[0]


def advance_history(
    z: np.ndarray, memory: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Pass only new times. The two filter delays retain the preceding input and output."""
    if z.ndim < 2 or z.shape[-1] != 60 or not z.shape[-2] or not np.isfinite(z).all():
        raise ValueError("expected time series of 60 finite salt deviations")
    shape = (2, *z.shape[:-2], 1, 12)
    if memory is None:
        memory = np.zeros(shape)
    if memory.shape != shape or not np.isfinite(memory).all():
        raise ValueError("invalid filter memory")
    delays = []
    sample = z[..., [0, 10, 19, 40, 49, 59]] / 0.3
    powers = np.concatenate((sample**2, sample**3), axis=-1)
    out = [powers]
    for tau, delay in zip((6.0, 30.0), memory, strict=True):
        decay = np.exp(-DT / tau)
        # Integrate a linearly varying input, using the same fully rested initial state.
        weight = tau / DT * (1 - decay)
        filtered, end = lfilter(
            [1 - weight, weight - decay], [1, -decay], powers, axis=-2, zi=delay
        )
        out.append(filtered)
        delays.append(end)
    return np.concatenate(out, axis=-1), np.stack(delays)


@dataclass(frozen=True)
class SaltNetwork:
    branch: np.ndarray
    trunk: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.branch.shape != (36, 48)
            or self.trunk.shape != (48, 60)
            or not all(np.isfinite(x).all() for x in (self.branch, self.trunk))
        ):
            raise ValueError("invalid nonlinear salt network")

    def correction(self, x: np.ndarray, mass: np.ndarray) -> np.ndarray:
        delta = 0.04 * (np.tanh(x @ self.branch) @ self.trunk)
        return delta - (delta @ mass)[..., None]


def rollout(
    model: Cell, current_a: np.ndarray, members: tuple[SaltNetwork, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return solid stoichiometries, salt in mol/L and terminal voltage for each member."""
    solid, z = linear_states(model, current_a[None], DT)
    x = history(z[0])
    salt = (
        np.stack([1 + z[0] + member.correction(x, model.mass) for member in members])
        if members
        else 1 + z
    )
    if (
        not np.isfinite(salt).all()
        or np.any(salt <= 0.01)
        or np.any((solid <= 0) | (solid >= 1))
        or np.max(abs(salt @ model.mass - 1)) > 1e-7
    ):
        raise ValueError("invalid electrode or electrolyte state")
    volts = np.stack([model.voltage(solid[0], c, current_a) for c in salt])
    if not np.isfinite(volts).all():
        raise ValueError("nonfinite SPMe voltage")
    return solid[0], salt, volts
