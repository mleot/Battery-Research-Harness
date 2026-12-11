"""Reusable segment groupings for pulse and cycling analyses."""

from typing import Self

from pydantic import model_validator

from battery.domain.base import DomainModel
from battery.domain.segment import DataSegment


class PulseSegments(DomainModel):
    """Ordered, non-overlapping segments for one pulse event in a single dataset revision."""

    baseline: DataSegment | None = None
    pulse: DataSegment
    relaxation: DataSegment | None = None

    @model_validator(mode="after")
    def _validate_segment_order(self) -> Self:
        if self.baseline is not None:
            if self.baseline.dataset != self.pulse.dataset:
                raise ValueError("baseline and pulse segments must share the same dataset revision")
            if self.baseline.stop_row_exclusive > self.pulse.start_row:
                raise ValueError("baseline segment must precede pulse segment without overlap")
        if self.relaxation is not None:
            if self.relaxation.dataset != self.pulse.dataset:
                raise ValueError(
                    "relaxation and pulse segments must share the same dataset revision"
                )
            if self.pulse.stop_row_exclusive > self.relaxation.start_row:
                raise ValueError("relaxation segment must follow pulse segment without overlap")
        return self
