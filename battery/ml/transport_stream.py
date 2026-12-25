"""Incremental, research-only SPMe rollouts with a fixed-size numerical checkpoint."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from battery.domain.base import DomainModel
from battery.domain.provenance import SHA256Hex, canonical_config_sha256
from battery.ml.spme_dynamics import DT, SaltNetwork, advance_history
from battery.simulation.spme_operator import Cell, linear_states
from battery.simulation.transport_parameters import TransportParameters


class _Values(DomainModel):
    """State *after* consuming the knot at time_s. The next packet repeats that knot."""

    version: Literal["1.0"] = "1.0"
    parameters: TransportParameters
    members_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    time_s: int = Field(ge=DT, le=86400, multiple_of=DT, strict=True)
    current_a: float = Field(ge=-4.5, le=4.5)
    stoichiometry: tuple[float, ...] = Field(min_length=12, max_length=12)
    linear_salt_deviation_mol_l: tuple[float, ...] = Field(min_length=60, max_length=60)
    filter_delays: tuple[float, ...] = Field(min_length=24, max_length=24)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not (0 < min(self.stoichiometry) and max(self.stoichiometry) < 1):
            raise ValueError("invalid solid stoichiometry")
        return self


class TransportState(_Values):
    """Digest detects accidental checkpoint edits. It does not authenticate the caller."""

    state_sha256: SHA256Hex

    @model_validator(mode="after")
    def _integrity(self) -> Self:
        payload = self.model_dump(mode="json", exclude={"state_sha256"})
        if canonical_config_sha256(payload) != self.state_sha256:
            raise ValueError("checkpoint digest mismatch")
        return self


class Window(DomainModel):
    """Absolute knot times. The first packet starts at zero, subsequent packets at the preceding end."""

    parameters: TransportParameters
    time_s: tuple[float, ...] = Field(min_length=2, max_length=121)
    current_a: tuple[float, ...] = Field(min_length=2, max_length=121)
    previous: TransportState | None = None

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        start = self.previous.time_s if self.previous else 0
        if (
            self.time_s[0] != start
            or self.time_s[-1] > min(start + 600, 86400)
            or any(t % DT for t in self.time_s)
            or any(a >= b for a, b in zip(self.time_s, self.time_s[1:], strict=False))
            or len(self.time_s) != len(self.current_a)
            or max(map(abs, self.current_a)) > 4.5
        ):
            raise ValueError("require a contiguous 5 s grid up to 600 s per packet and ±4.5 A")
        if self.previous and (
            self.previous.parameters != self.parameters
            or self.current_a[0] != self.previous.current_a
        ):
            raise ValueError("cannot change the stack, operating conditions or boundary current")
        return self


@dataclass(frozen=True)
class Segment:
    state: TransportState
    time_s: np.ndarray
    current_a: np.ndarray
    stoichiometry: np.ndarray
    salt_mol_m3: np.ndarray
    voltage_v: np.ndarray


@lru_cache(maxsize=8)
def _model(parameters: TransportParameters) -> Cell:
    return Cell(parameters.initial_soc, parameters.temperature_c, parameters=parameters)


def _fingerprint(members: tuple[SaltNetwork, ...]) -> str:
    digest = sha256()
    for member in members:
        for array in (member.branch, member.trunk):
            digest.update(np.asarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def advance(window: Window, members: tuple[SaltNetwork, ...]) -> Segment:
    """Advance one packet and return only new samples. Preserve every member for uncertainty analysis."""
    if len(members) != 3:
        raise ValueError("expected three salt networks")
    model = _model(window.parameters)
    digest = _fingerprint(members)
    prev = window.previous
    solid0 = z0 = memory = None
    if prev is not None:
        if prev.members_sha256 != digest:
            raise ValueError("checkpoint belongs to a different ensemble")
        solid0 = np.asarray(prev.stoichiometry)[None]
        z0 = np.asarray(prev.linear_salt_deviation_mol_l)[None]
        memory = np.asarray(prev.filter_delays).reshape(2, 1, 12)
        if abs(z0[0] @ model.mass) > 1e-7:
            raise ValueError("invalid saved electrolyte inventory")
    time = np.arange(int(window.time_s[0]), int(window.time_s[-1]) + DT, DT)
    current = np.interp(time, window.time_s, window.current_a)
    solids, linear = linear_states(model, current[None], DT, initial_solid=solid0, initial_z=z0)
    # The repeated first knot drives the next ramp but was already consumed by the filters.
    first = int(prev is not None)
    solid = solids[0, first:]
    z = linear[0, first:]
    current = current[first:]
    if not np.isfinite(solid).all() or np.any((solid <= 0) | (solid >= 1)):
        raise ValueError("solid outside physical bounds")
    x, delays = advance_history(z, memory)
    salt = np.stack([1 + z + m.correction(x, model.mass) for m in members])
    if (
        not np.isfinite(salt).all()
        or np.min(salt) <= 0.01
        or np.max(abs(salt @ model.mass - 1)) > 1e-7
    ):
        raise ValueError("invalid salt concentration or inventory")
    volts = np.stack([model.voltage(solid, c, current) for c in salt])
    if not np.isfinite(volts).all() or np.any((volts < 2.5) | (volts > 4.2)):
        raise ValueError("invalid voltage or exceeded Chen2020 cutoffs")
    values = _Values(
        parameters=window.parameters,
        members_sha256=digest,
        time_s=int(time[-1]),
        current_a=float(current[-1]),
        stoichiometry=tuple(solid[-1]),
        linear_salt_deviation_mol_l=tuple(z[-1]),
        filter_delays=tuple(delays.ravel()),
    )
    payload = values.model_dump(mode="json")
    state = TransportState(**payload, state_sha256=canonical_config_sha256(payload))
    return Segment(state, time[first:], current, solid, 1000 * salt, volts)


class StreamTrace(DomainModel):
    time_s: tuple[int, ...]
    current_a: tuple[float, ...]
    voltage_v: tuple[float, ...]
    voltage_std_mv: tuple[float, ...]
    negative_surface_mol_m3: tuple[float, ...]
    positive_surface_mol_m3: tuple[float, ...]
    electrolyte_mol_m3: tuple[tuple[float, ...], ...] | None = Field(
        default=None,
        description="Time by 60 nodes. Negative electrode, separator and positive electrode each have 20 nodes.",
    )


@lru_cache(maxsize=1)
def _surface_maxima() -> tuple[float, float]:
    from battery.ml.field_constraints import Geometry

    negative, positive = Geometry.chen().maximum_mol_m3
    return float(negative), float(positive)


def summarize(segment: Segment, include_electrolyte: bool) -> StreamTrace:
    """Ensemble means, population spread and pinned Galerkin particle surface nodes."""
    surface = segment.stoichiometry[:, [5, 11]] * _surface_maxima()
    return StreamTrace(
        time_s=tuple(segment.time_s),
        current_a=tuple(segment.current_a),
        voltage_v=tuple(segment.voltage_v.mean(0)),
        voltage_std_mv=tuple(1000 * segment.voltage_v.std(0)),
        negative_surface_mol_m3=tuple(surface[:, 0]),
        positive_surface_mol_m3=tuple(surface[:, 1]),
        electrolyte_mol_m3=tuple(map(tuple, segment.salt_mol_m3.mean(0)))
        if include_electrolyte
        else None,
    )
