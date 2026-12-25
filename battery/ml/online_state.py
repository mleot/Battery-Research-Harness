"""Causal Bayesian state estimation over a small bank of streaming SPMe trajectories."""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator
from scipy.special import softmax

from battery.domain.base import DomainModel
from battery.ml.spme_dynamics import SaltNetwork
from battery.ml.transport_stream import TransportState, Window, advance
from battery.simulation.transport_parameters import TransportParameters


class Observer(DomainModel):
    """Fixed hypotheses with uniform initial mass. Sensor noise is independent Gaussian."""

    version: Literal["1.0"] = "1.0"
    hypotheses: tuple[TransportParameters, ...] = Field(min_length=2, max_length=8)
    sensor_sigma_mv: float = Field(default=2.0, ge=0.1, le=50)
    gate_sigma: float = Field(default=6.0, ge=1, le=10)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if len(set(self.hypotheses)) != len(self.hypotheses):
            raise ValueError("expected distinct SPMe hypotheses")
        return self


class ObserverState(DomainModel):
    """Trusted restart state. Keep every candidate, including low-probability ones."""

    spec: Observer
    checkpoints: tuple[TransportState, ...]
    log_weights: tuple[float, ...]

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        if (
            tuple(c.parameters for c in self.checkpoints) != self.spec.hypotheses
            or len({(c.time_s, c.current_a, c.members_sha256) for c in self.checkpoints}) != 1
            or len(self.log_weights) != len(self.checkpoints)
            or max(self.log_weights) != 0
        ):
            raise ValueError("expected aligned checkpoints and log weights centered at maximum")
        return self

    def probabilities(self) -> np.ndarray:
        return softmax(self.log_weights)


@dataclass(frozen=True)
class Forecast:
    """Voltage in V and 12 dimensionless particle stoichiometries at each new time."""

    voltage_v: np.ndarray
    stoichiometry: np.ndarray


@dataclass(frozen=True)
class Update:
    time_s: np.ndarray
    forecast: Forecast
    open_loop: Forecast
    posterior_stoichiometry: np.ndarray
    state: ObserverState
    observation: Literal["missing", "rejected", "assimilated"]


def observe(
    spec: Observer,
    time_s: tuple[float, ...],
    current_a: tuple[float, ...],
    members: tuple[SaltNetwork, ...],
    *,
    end_voltage_v: float | None = None,
    previous: ObserverState | None = None,
) -> Update:
    """Forecast all new knots before consuming at most one reading at the last knot.

    A packet rejected by any forward model fails as a whole. A valid packet with
    no supported measurement advances every hidden state and keeps prior weights.
    """
    if previous is not None and previous.spec != spec:
        raise ValueError("cannot change observer settings on resume")
    if end_voltage_v is not None and not 2.5 <= end_voltage_v <= 4.2:
        raise ValueError("expected finite terminal voltage between 2.5 and 4.2 V")
    segments = [
        advance(
            Window(
                parameters=parameters,
                time_s=time_s,
                current_a=current_a,
                previous=previous.checkpoints[i] if previous else None,
            ),
            members,
        )
        for i, parameters in enumerate(spec.hypotheses)
    ]
    voltage = np.stack([row.voltage_v.mean(axis=0) for row in segments])
    solids = np.stack([row.stoichiometry for row in segments])
    logits = np.array(previous.log_weights) if previous else np.zeros(len(segments))
    prior = softmax(logits)
    forecast = Forecast(prior @ voltage, np.einsum("i,itk->tk", prior, solids))
    open_loop = Forecast(voltage.mean(axis=0), solids.mean(axis=0))
    outcome = "missing"
    if end_voltage_v is not None:
        innovation = 1000 * (end_voltage_v - voltage[:, -1]) / spec.sensor_sigma_mv
        if np.min(abs(innovation)) > spec.gate_sigma:
            outcome = "rejected"
        else:
            logits -= 0.5 * innovation**2
            logits -= logits.max()
            outcome = "assimilated"
    state = ObserverState(
        spec=spec,
        checkpoints=tuple(row.state for row in segments),
        log_weights=tuple(logits),
    )
    return Update(
        time_s=segments[0].time_s,
        forecast=forecast,
        open_loop=open_loop,
        posterior_stoichiometry=state.probabilities() @ solids[:, -1],
        state=state,
        observation=outcome,
    )


def errors(
    forecast: Forecast,
    voltage_v: np.ndarray,
    surface_mol_m3: np.ndarray,
) -> dict[str, float]:
    """Score forecasts against independent terminal and particle-surface traces."""
    from battery.ml.field_constraints import Geometry

    n = len(voltage_v)
    if (
        not n
        or voltage_v.shape != (n,)
        or surface_mol_m3.shape != (n, 2)
        or forecast.voltage_v.shape != (n,)
        or forecast.stoichiometry.shape != (n, 12)
        or any(
            not np.isfinite(x).all()
            for x in (voltage_v, surface_mol_m3, forecast.voltage_v, forecast.stoichiometry)
        )
    ):
        raise ValueError("expected complete aligned forecasts and reference outputs")
    # The pinned Galerkin discretization stores each surface at its final node.
    concentration = forecast.stoichiometry[:, [5, 11]] * Geometry.chen().maximum_mol_m3
    negative, positive = np.sqrt(np.mean((concentration - surface_mol_m3) ** 2, axis=0))
    return dict(
        voltage_rmse_mv=float(1000 * np.sqrt(np.mean((forecast.voltage_v - voltage_v) ** 2))),
        negative_surface_rmse_mol_m3=float(negative),
        positive_surface_rmse_mol_m3=float(positive),
    )
