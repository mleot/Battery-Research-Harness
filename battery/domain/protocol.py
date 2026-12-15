"""Experimental protocols and their actual executions."""

from datetime import UTC
from typing import Literal, Self

from pydantic import AwareDatetime, model_validator

from battery.domain.base import DomainModel, NonBlankText, Revision

ProtocolFamily = Literal[
    "aging",
    "rate_capability",
    "hppc",
    "gitt",
    "ici",
    "eis",
    "formation",
    "dcir",
    "pocv",
    "pulse",
    "slow_cycle",
    "custom",
]


class Protocol(DomainModel):
    """The intended procedure at a named protocol revision."""

    protocol_id: NonBlankText
    revision: Revision
    name: NonBlankText
    family: ProtocolFamily
    target_temperature_c: float | None = None
    procedure_ref: NonBlankText
    recipe_summary: NonBlankText | None = None


class TestRun(DomainModel):
    """One physical execution, with optional details for archived runs."""

    run_id: NonBlankText
    protocol_id: NonBlankText
    protocol_revision: Revision
    cell_id: NonBlankText | None = None
    instrument_id: NonBlankText | None = None
    channel_id: NonBlankText | None = None
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    status: Literal["running", "completed", "aborted", "unknown"]
    deviations: tuple[NonBlankText, ...] = ()

    @model_validator(mode="after")
    def _validate_run_timing(self) -> Self:
        if self.status == "running":
            if self.started_at is None:
                raise ValueError("a running test requires started_at")
            if self.ended_at is not None:
                raise ValueError("a running test cannot have ended_at")
        if (
            self.started_at is not None
            and self.ended_at is not None
            and self.ended_at.astimezone(UTC) < self.started_at.astimezone(UTC)
        ):
            raise ValueError("ended_at must be at or after started_at")
        return self


class ProtocolProgram(DomainModel):
    """A sampled current recipe. Interpolate linearly between knots, including ramps."""

    protocol_id: NonBlankText
    revision: Revision
    time_s: tuple[float, ...]
    current_a: tuple[float, ...]
    convention: Literal["charging_positive"] = "charging_positive"
    interpolation: Literal["linear"] = "linear"

    @model_validator(mode="after")
    def _grid(self) -> Self:
        if len(self.time_s) < 2 or len(self.time_s) != len(self.current_a):
            raise ValueError("require at least two aligned time and current samples")
        if self.time_s[0] != 0 or any(
            b <= a for a, b in zip(self.time_s, self.time_s[1:], strict=False)
        ):
            raise ValueError("time_s must increase strictly from zero")
        return self
